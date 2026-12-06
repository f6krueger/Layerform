"""Layerform: layered retopology for Blender.

Select a mesh, open the sidebar (N) > Layerform, and press Build. The new mesh is built beside the source: the model
cut into parts (the tubes its slices find), each part ringed in layers, the layers joined, the paint baked across.
"""
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from . import core

bl_info = {  # (for Blender before 4.2, which reads this instead of blender_manifest.toml)
    "name": "Layerform",
    "author": "f6krueger",
    "version": (0, 1, 4),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > Layerform",
    "description": "Layered retopology: rings round each part of any model",
    "category": "Mesh",
}


def _is_mesh(self, o):
    return o.type == 'MESH'


class LayerformSettings(bpy.types.PropertyGroup):
    mode: EnumProperty(
        name="Layers",
        items=[('LEVELS', "Levelled", "Measurement layers first, then fill where the shape needs it, chosen per part"),
               ('EVEN', "Even", "A layer every Spacing")],
        default='LEVELS')
    spacing: FloatProperty(name="Spacing", description="Even mode: the distance between layers",
                           default=0.025, min=0.002, soft_max=0.1, unit='LENGTH')
    edge: FloatProperty(name="Edge length", description="The spacing of vertices round each ring",
                        default=0.02, min=0.002, soft_max=0.1, unit='LENGTH')
    levels: IntProperty(name="Levels", description="Levelled mode: fill levels after the measurement layers",
                        default=3, min=0, max=6)
    axis: BoolProperty(name="Cut along each limb", default=True,
                       description="Limbs, hands and fingers cut square to their own middle line (trunk and head stay level)")
    qcaps: BoolProperty(name="Quad caps", default=True, description="Ends (fingertips, crown) finish in quads")
    vary: BoolProperty(name="Trunk rings by size", default=True,
                       description="Trunk and head rings take their own perimeter's vertex count (clears the armpit crease)")
    uv: EnumProperty(name="UVs", items=[('tubes', "Tube strips", "A strip per part, seams down its back"),
                                        ('frontback', "Front/back (for painting)",
                                         "Two pieces cut down the sides, laid out as the front and back views; spots "
                                         "the views can't lay flat (hands) as small islands underneath"),
                                        ('smart', "Smart UV Project", "Blender's automatic unwrap")], default='tubes')
    flat: IntProperty(name="Flattening passes", description="Passes making quads flat while sliding along the source",
                      default=1000, min=0, soft_max=3000)
    bake: BoolProperty(name="Bake the source's maps", default=True,
                       description="Colour, ORM and normal maps baked from the source onto the new UVs (needs Cycles)")
    proxy: BoolProperty(name="Quick (cut a decimated copy)", default=False,
                        description="A dense source (a high) is cut from a copy decimated to Proxy vertices: much faster; "
                                    "the maps are still baked from the full source")
    proxy_verts: IntProperty(name="Proxy vertices", default=25000, min=2000, soft_max=100000,
                             description="The decimated copy's vertex count")
    sym: BoolProperty(name="Make symmetric", default=False,
                      description="Centre the source across Y = 0 and mirror its left half (+Y) onto its right first")
    bake_from: PointerProperty(name="Bake from", type=bpy.types.Object, poll=_is_mesh,
                               description="Bake the maps from this mesh instead of the source (e.g. the high); "
                                           "its own surface gives the normal map when it has none")


class LAYERFORM_OT_build(bpy.types.Operator):
    bl_idname = "layerform.build"
    bl_label = "Build"
    bl_description = "Build the layered retopology of the active mesh as a new object"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        s = context.scene.layerform
        src = context.active_object
        opt = dict(e=s.edge, axis=int(s.axis), qcaps=int(s.qcaps), vary=int(s.vary), vary_step=0.25, uv=s.uv, flat=s.flat,
                   bake=int(s.bake), sym=int(s.sym))
        if s.proxy:
            opt['proxy'] = s.proxy_verts
        if s.bake and s.bake_from and s.bake_from != src:
            opt['bake_from'] = s.bake_from.name
        if s.mode == 'LEVELS':
            opt['levels'] = s.levels
        else:
            opt['h'] = s.spacing
        lines = []
        def log(*a):
            lines.append(' '.join(str(x) for x in a))
            print('Layerform:', *a)
        try:
            ob = core.build(src, src.name + '_layerform', log=log, **opt)
        except Exception as ex:  # (shown to the user, not swallowed)
            self.report({'ERROR'}, f"Layerform failed: {ex}")
            raise
        for o in context.view_layer.objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        mesh_line = next((l for l in lines if 'verts,' in l and 'quads' in l), '')
        self.report({'INFO'}, f"Layerform: {ob.name} {mesh_line}")
        return {'FINISHED'}


class LAYERFORM_OT_relayout(bpy.types.Operator):
    bl_idname = "layerform.relayout"
    bl_label = "Relayout front/back"
    bl_description = ("New front/back UVs on the active mesh and its maps baked again: from Bake from if set, otherwise "
                      "from the mesh's own current paint")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        s = context.scene.layerform
        ob = context.active_object
        bf = s.bake_from if s.bake_from and s.bake_from != ob else None
        try:
            core.relayout(ob, bake_from=bf, uv='frontback', log=lambda *a: print('Layerform:', *a))
        except Exception as ex:
            self.report({'ERROR'}, f"Layerform relayout failed: {ex}")
            raise
        self.report({'INFO'}, f"Layerform: {ob.name} relaid out front/back")
        return {'FINISHED'}


class LAYERFORM_PT_panel(bpy.types.Panel):
    bl_label = "Layerform"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Layerform"

    def draw(self, context):
        s = context.scene.layerform
        col = self.layout.column()
        col.prop(s, "mode")
        if s.mode == 'LEVELS':
            col.prop(s, "levels")
        else:
            col.prop(s, "spacing")
        col.prop(s, "edge")
        col.prop(s, "axis")
        col.prop(s, "qcaps")
        col.prop(s, "vary")
        col.prop(s, "uv")
        col.prop(s, "flat")
        col.prop(s, "sym")
        col.prop(s, "proxy")
        if s.proxy:
            col.prop(s, "proxy_verts")
        col.prop(s, "bake")
        if s.bake:
            col.prop(s, "bake_from")
        col.separator()
        col.operator("layerform.build", icon='MOD_REMESH')
        col.operator("layerform.relayout", icon='UV')
        o = context.active_object
        if o and o.type == 'MESH' and 'level' in o.data.attributes:
            col.separator()
            col.label(text="Select by level: Object Data > Vertex Groups")


classes = (LayerformSettings, LAYERFORM_OT_build, LAYERFORM_OT_relayout, LAYERFORM_PT_panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.layerform = PointerProperty(type=LayerformSettings)


def unregister():
    del bpy.types.Scene.layerform
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
