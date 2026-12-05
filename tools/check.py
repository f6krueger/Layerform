# Checks a Layerform result against its source, for whoever ran it (Claude's measuring tool, 2026-12-05):
#
#   blender -b <file.blend> --python-exit-code 1 -P tools/check.py -- <result object> <source object>
#
# Prints: vertices, quads, triangles by where they came from (the faces' 'src' attribute), slivers (a triangle with an
# angle under 10 degrees), quads folded past 5 degrees, open or shared edges, mirror symmetry across y = 0 when the source
# has it, and the distance each way between the source's surface and the result's. Exits 1 when the result has open or
# shared edges, so a script can stop on it. A project's own gates (thresholds, palette, rig) stay in that project.
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

a = sys.argv[sys.argv.index('--') + 1:]
res, src = bpy.data.objects[a[0]], bpy.data.objects[a[1]]
NAMES = {0: 'part', 1: 'zipper', 2: 'cap', 3: 'join', 4: 'fold split'}


def world_bm(o):
    b = bmesh.new()
    b.from_mesh(o.data)
    b.transform(o.matrix_world)
    return b


rb, sb = world_bm(res), world_bm(src)
srcl = rb.faces.layers.int.get('src')
quads = [f for f in rb.faces if len(f.verts) == 4]
tris = [f for f in rb.faces if len(f.verts) == 3]
by = {}
for f in tris:
    k = NAMES.get(f[srcl], '?') if srcl else '?'
    by[k] = by.get(k, 0) + 1
sliv = 0
for f in tris:
    A, B, C = (v.co for v in f.verts)
    if min((B - A).angle(C - A, 0), (A - B).angle(C - B, 0), (A - C).angle(B - C, 0)) < math.radians(10):
        sliv += 1
fold = 0
for f in quads:
    A, B, C, D = (v.co for v in f.verts)
    n1, n2 = (B - A).cross(C - A), (C - A).cross(D - A)
    if n1.length > 1e-14 and n2.length > 1e-14 and math.degrees(n1.angle(n2)) > 5:
        fold += 1
nonman = sum(1 for e in rb.edges if len(e.link_faces) != 2)
sv = np.array([v.co[:] for v in sb.verts])
symmetric = np.abs(np.sort(sv[:, 1]) + np.sort(sv[:, 1])[::-1]).max() < 1e-3
mirror = ''
if symmetric:
    kd = KDTree(len(rb.verts))
    for i, v in enumerate(rb.verts):
        kd.insert(v.co, i)
    kd.balance()
    worst = max(kd.find(Vector((v.co.x, -v.co.y, v.co.z)))[2] for v in rb.verts)
    mirror = f'; mirror gap {worst * 1000:.3f} mm'
RT, ST = BVHTree.FromBMesh(rb), BVHTree.FromBMesh(sb)
s2r = np.array([RT.find_nearest(v.co)[3] for v in sb.verts]) * 1000
r2s = np.array([ST.find_nearest(v.co)[3] for v in rb.verts]) * 1000
print(f'CHECK {res.name}: {len(rb.verts)} verts, {len(quads)} quads, {len(tris)} tris {by}, slivers {sliv}, '
      f'quads folded >5deg {fold}, open/shared edges {nonman}{mirror}')
print(f'CHECK source->result {np.median(s2r):.2f} mm median, {s2r.max():.1f} max; result->source {np.median(r2s):.2f} median, '
      f'{r2s.max():.1f} max')
if nonman:
    sys.exit(1)
