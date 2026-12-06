# Layerform from the command line (for scripted use; the same build() the add-on runs):
#
#   blender -b <file.blend> -P cli/layerform_cli.py -- src=<object> out=<new object> [save=<out.blend>] [glb=<out.glb>]
#       [preset=recommended] [h=..] [e=..] [levels=..] [axis=1] [qcaps=1] [uv=tubes|frontback] [flat=..] [bake=0] ...
#   blender -b <file.blend> -P cli/layerform_cli.py -- obj=<existing object> [uv=frontback] [bake_from=<high>] [mat=..]
#       [res=..] [save=..]   (relayout: new UVs on an existing mesh, its maps baked again)
#
# save= writes the whole file with the new object (save=same overwrites the opened file); glb= exports the new object
# alone. Options are those of layerform.core.build (see its notes). preset=recommended sets levels=3 e=0.02 axis=1
# qcaps=1 uv=tubes (anything given after it still wins).
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy  # noqa: E402
from layerform import core  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
opt = dict(a.split('=', 1) for a in argv if '=' in a)
save, glb = opt.pop('save', None), opt.pop('glb', None)
if 'obj' in opt:
    # (relayout: new UVs on an existing mesh and its maps baked again - obj=<object> [uv=frontback] [bake_from=<high>]
    # [mat=<name>] [res=2048])
    ob = core.relayout(opt.pop('obj'), bake_from=opt.pop('bake_from', None), mat=opt.pop('mat', None),
                       uv=opt.pop('uv', 'frontback'), res=int(opt.pop('res', 2048)), log=lambda *a: print('LAYERFORM', *a))
    src = None
else:
    src, out = opt.pop('src'), opt.pop('out')
if opt.pop('preset', None) == 'recommended':
    opt = {**{k: str(v) for k, v in core.RECOMMENDED.items()}, **opt}
if src:
    ob = core.build(src, out, log=lambda *a: print('LAYERFORM', *a), **opt)
if save:
    path = bpy.data.filepath if save == 'same' else os.path.abspath(save)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print('LAYERFORM saved', path)
if glb:
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(glb), export_format='GLB', use_selection=True, export_yup=True)
    print('LAYERFORM glb', round(os.path.getsize(glb) / 1024), 'KB')
