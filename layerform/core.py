"""Layerform core: layered retopology of any mesh.

Moved from Ironstriders (art/models/src/gen/slice-retopo.py, 2026-12-05) into its own project. The history and the
reasoning behind each step, as written there:

Slice retopology (owner, 2026-12-05: "I want to be able to use this for any model. With vertices like a 3D printer with
layers of vertices" ... "go ahead with horizontal first and see how it looks" ... "it should put the vertices around
each of the fingers to hold the shape, essentially cutting each part out of any model"). Any mesh, no template:
  blender -b <file.blend> -P art/models/src/gen/slice-retopo.py -- <out.blend> src=<object> out=<new object>
    [h=<layer spacing m, 0.025>] [e=<edge length m, 0.025>] [flat=<passes, 1000>] [mat=<new material name>]
    [glb=<size check .glb>] [levels=<n> [maxlevel=<k>]] [relax=<end smoothing passes, 0>]
    [smooth=<slice the source subdivided smooth n levels, 0>] [lockz=<1: rings stay on their layers, 0>]
    [axis=1] [qcaps=1] [uv=tubes] [quads=1] [corners=<deg>]
  (owner, 2026-12-05: "I love all these ideas. Implement and lets see it"; each kept only where it measured better:)
  axis=1: each limb, hand and finger cut square to its own middle line (eased level toward its joins; a cut that
    takes in a neighbour or crosses the ring above is pushed back toward level); the trunk and head stay level (a tilted
    cut there stepped over her nose). Kept: fewer triangles and slivers, a closer fit.
  qcaps=1: caps end in quads round the tip (a ring of four in one quad). Kept: cap triangles 90 -> 2.
  uv=tubes: seams down each part's back (the trunk's and head's on the back midline) and round its ends, then
    unwrapped and packed: a strip a part, the face whole. Kept.
  quads=1: ring counts carried through splits so joins zip in quads (chords padded toward each child's own count).
    Off by default: at equal vertex counts it folded more quads and made more slivers than it saved at the joins.
  corners=<deg>: ring vertices snapped to the outline's facet corners. Off by default: no fewer folded quads.
  vary=1 [vary_step=0.25] (Layerform 0.1.1, owner: "fix the armpit crease next"): the trunk-and-head part's rings each take
    their own perimeter's vertex count, changed only when a quarter off. One count from the part's middle (about the
    neck's) spread the shoulder rings so thin that the arm's top creased where it joined them. Kept: the crease gone;
    slivers 230 -> 186, fold splits 776 -> 676, worst fit 6.4 -> 5.8 mm; triangles 1,094 -> 1,130 (the count changes
    zip in triangles). vary_step 0.4: fewer triangles (1,004) but the worst fit 9.3 mm.
  Recommended: levels=3 e=0.02 axis=1 qcaps=1 uv=tubes vary=1 vary_step=0.25.
  levels=n (owner, 2026-12-05: "taking base measurements and then building in layers from wide and narrow points and
  then it fills in with a second layer that does this. Then we could just select the layers and have greater or less
  definition"): the layers not every h but levelled - level 0 the measurements (the top and bottom, just above and below
  each split, merge and end, each part's widest and narrowest), each further level halving the gaps whose middle
  departs from its ends' blend by over 4 mm, then 2, then 1 (a gap over 8 cm always split at level 1; no layers under
  8 mm apart); each vertex tagged with its layer's level (attribute 'level', vertex groups level_0..level_n);
  maxlevel=k builds with levels up to k only. parts=1 (the default with levels): the layers chosen per part - the parts
  are the tubes the cuts find (an outline followed down until it splits, merges or ends: her head-neck-trunk, each arm,
  hand, finger, the trunk below the arms, each leg), each with its own level 0 (its own ends, widest and narrowest) and
  fill, joined to its neighbours only at those events; parts=0: whole-body layers (a hand's layers cut the thighs too).

  1. layers: the model cut by horizontal planes every h, from just above its lowest point to just under its highest;
     each cut gives closed outlines (a torso, two arms, five fingers ...);
  2. outlines matched layer to layer by how near they lie; an unbranched run of matched outlines is a tube and takes one
     vertex count (its middle perimeter over e, even, at least 4), so its layers join in quads;
  3. each outline ringed: that many vertices at even spacing, starting at its front (+x) - on the middle line for an
     outline across it - so the rings stack in columns and come out mirror images;
  4. layers joined: a tube's rings by quads (a zipper, triangles where counts differ); where an outline splits into
     several below (the legs, the arms off the trunk, the fingers) or several merge (an ear into the head), the one
     outline's ring is shared out among the others (each of its vertices to the nearest), and the gaps between its
     shares closed by chords straight across it, each chord shared by the two sides it parts and settled onto the skin
     under (or over) it; an outline with nothing below or above capped, its middle on the skin;
  5. made exactly symmetric across y = 0 when the model is (its left half mirrored onto its right), triangle pairs
     joined into quads, then flattened (each quad toward its plane, sliding along the source's skin, the source's skin
     pulling the mesh out to it so nothing thins; flat=<passes>, 0 skips it); quads still folded past 4.5 degrees split
     (the gates' 5), smooth shaded;
  6. the source's maps (colour, ORM, normal, as its first material has them) baked onto new UVs.
Options added in 0.1.2 and 0.1.3 (off by default; a default build is unchanged, checked on man_LOD1_sym: same 7781 verts, faces
and fit): proxy=<n> cuts a copy decimated to about n vertices when the source has more (a high: much faster, the
maps still baked from the full source); sym=1 centres the source across y = 0 and mirrors its left half onto its right before step 1, so any model
comes out symmetric; bake_from=<object> bakes the maps from another object (a high) with the same shift and mirror, its
normal map from its own surface when it has none. On the Ironstriders man (LOD1 sym=1 bake_from=LOD0): 7778 verts,
the high's face and skin, no ORM (the high has none).
0.1.4: sym smooths a 10 mm band down the middle (the halves met in a crease a normal bake showed as a line);
uv=frontback and relayout() (front and back views for painting, see frontback_uvs); the cuts can no longer walk a
non-manifold outline forever.
Gates: art/models/src/gen/gates/<file>-<model>.json (CLAUDE.md).
"""
import bpy, bmesh, sys, math, os
import numpy as np
from collections import defaultdict
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

RECOMMENDED = dict(levels=3, e=0.02, axis=1, qcaps=1, uv='tubes', vary=1, vary_step=0.25)


def build(src, out, log=print, **opt):
    """Build the layered retopology of mesh object `src` (an object or its name) as a new object named `out`, in the
    current scene. Options (all optional) as in the notes above: h, e, levels, maxlevel, parts, axis, qcaps, quads,
    corners, uv ('smart' | 'tubes'), flat, relax, smooth, lockz, mat, bake. Returns the new object."""
    OPT = dict(opt)
    SRC = src
    NAME = out
    H = float(OPT.get('h', 0.025))
    E = float(OPT.get('e', 0.025))
    MAT = OPT.get('mat', NAME + '-mat')
    BAKE = int(OPT.get('bake', 1))  # (bake the source's maps onto the new UVs; 0 skips it)
    SYMO = int(OPT.get('sym', 0))  # (1: the source centred across y = 0 and its left half (+y) mirrored onto its right first)
    BFROM = OPT.get('bake_from') or None  # (an object to bake the maps from instead of the source, e.g. the high; its normal
    # map is baked from its own surface when it has none)
    PROXY = int(OPT.get('proxy', 0))  # (n: a source over n vertices cut from a copy decimated to about n, for speed; the
    # maps still baked from the full source (or bake_from); 0 off)
    MINV = 4
    LEVELS = int(OPT.get('levels', 0))  # (0: even layers every h; n: levelled layers, level 0 the measurements, 1..n the fill)
    MAXLEVEL = int(OPT.get('maxlevel', LEVELS))  # (build with the layers up to this level only)
    PROBE, MINGAP, GMAX, T1 = 0.002, 0.008, 0.08, 0.004  # (probe cuts; closest layers; longest unsplit gap; level 1's error)
    SPLIT_DEG = 4.5
    ITER = int(OPT.get('flat', 1000))  # (flattening passes; 0 skips it)
    RELAX = int(OPT.get('relax', 0))  # (end smoothing passes after the flattening)
    SMOOTH = int(OPT.get('smooth', 0))  # (slice the source subdivided smooth this many levels)
    LOCKZ = int(OPT.get('lockz', 0))  # (1: rings kept on their layers while flattening)
    AXIS = int(OPT.get('axis', 0))  # (1: each part cut square to its own middle line, easing level toward its joins)
    QUADS = int(OPT.get('quads', 0))  # (1: ring counts carried through splits so joins zip in quads; caps too)
    QCAPS = int(OPT.get('qcaps', QUADS))  # (1: caps end in quads round the tip, not a fan of triangles)
    CORNERS = float(OPT.get('corners', 0))  # (degrees: ring vertices snap to the outline's facet corners turning at least this; 0 off)
    VARY_STEP = float(OPT.get('vary_step', 0.25))  # (with vary: a ring's count changes only when its own is this share off)
    VARY = int(OPT.get('vary', 0))  # (1: a trunk-and-head ring's vertex count from its own perimeter, not the part's middle one)
    UVT = OPT.get('uv', 'smart') == 'tubes'  # (uv=tubes: seams down each part's back and round its ends, then unwrapped)
    WMAX, WSKIN, WH, WLAP = 30.0, 4.0, 12.0, 0.3  # (flatness ramps 1..WMAX; her skin, her pull, smoothing)
    RES = int(OPT.get('res', 2048))  # (the baked maps' size in pixels)
    scene = bpy.context.scene

    if NAME in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[NAME])
    if MAT in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[MAT])
    for r in ('color', 'orm', 'normal'):
        if f'{MAT}_{r}' in bpy.data.images:
            bpy.data.images.remove(bpy.data.images[f'{MAT}_{r}'])

    # ---- the source, world space, triangles
    src = SRC if not isinstance(SRC, str) else bpy.data.objects[SRC]
    bfrom = bpy.data.objects[BFROM] if BFROM else src
    TEMP = []
    PROXIED = False
    if SYMO:
        # (a symmetric copy, world space: centred on y = 0 by the source's mean, then its left half mirrored onto its right
        # with its UVs, as Ironstriders' sym-base.py; a bake_from object gets the same shift and mirror, so both line up)
        cy = float(np.mean([(src.matrix_world @ v.co).y for v in src.data.vertices]))
        def symcopy(o):
            c = o.copy()
            c.data = o.data.copy()
            scene.collection.objects.link(c)
            c.data.transform(o.matrix_world)
            c.matrix_world = Matrix.Identity(4)
            b = bmesh.new()
            b.from_mesh(c.data)
            for v in b.verts:
                v.co.y -= cy
            bmesh.ops.symmetrize(b, input=b.verts[:] + b.edges[:] + b.faces[:], direction='Y', dist=1e-4)
            bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=1e-6)
            # (the two halves meet at an angle where the source was off the plane: a 10 mm band smoothed, fading out, the
            # plane's own vertices kept on it. Measured on the man's high, the chest's midline fold (median / 90th pct):
            # 50.8 / 94.7 deg plain, 6.0 / 19.7 with a 6 mm band x10, 3.3 / 7.7 with 10 mm x20 (the skin beside it 2.7 /
            # 8.3); a normal bake showed the plain fold as a line. Snapping near-plane vertices onto it first measured
            # better (1.1) but left faces in the plane that the mirror doubled - 644 non-manifold edges, and the cuts then
            # walked forever: dropped)
            BAND = 0.010
            band = [v for v in b.verts if abs(v.co.y) < BAND]
            for _ in range(20):
                new = []
                for v in band:
                    nb = [e.other_vert(v).co for e in v.link_edges]
                    p = v.co.lerp(sum(nb, Vector()) / len(nb), 0.5 * (1 - abs(v.co.y) / BAND))
                    if abs(v.co.y) < 1e-7:
                        p.y = 0.0
                    new.append(p)
                for v, p in zip(band, new):
                    v.co = p
            b.to_mesh(c.data)
            b.free()
            TEMP.append(c)
            return c
        src0 = src
        src = symcopy(src)
        bfrom = symcopy(bfrom) if BFROM else src
        log('symmetrized', src0.name, 'centred by', round(-cy * 1000, 2), 'mm', '(and ' + BFROM + ')' if BFROM else '')
    if PROXY and len(src.data.vertices) > PROXY:
        # (the cuts walk every edge in plain Python, so their time grows with the source's density; a decimated copy is
        # cut instead, kept symmetric when sym is on, and the full source stays the bake's)
        full = src
        c = src.copy()
        c.data = src.data.copy()
        scene.collection.objects.link(c)
        c.data.transform(src.matrix_world)
        c.matrix_world = Matrix.Identity(4)
        dm = c.modifiers.new('layerform-proxy', 'DECIMATE')
        dm.decimate_type = 'COLLAPSE'
        dm.ratio = PROXY / len(src.data.vertices)
        if SYMO:
            dm.use_symmetry = True
            dm.symmetry_axis = 'Y'
        dg = bpy.context.evaluated_depsgraph_get()
        pm = bpy.data.meshes.new_from_object(c.evaluated_get(dg))
        c.modifiers.clear()
        old = c.data
        c.data = pm
        if old.users == 0:
            bpy.data.meshes.remove(old)
        TEMP.append(c)
        src = c
        PROXIED = True
        log('proxy:', len(full.data.vertices), 'verts cut as', len(pm.vertices), '(baked from', bfrom.name + ')')
    bm = bmesh.new()
    if SMOOTH:
        # (the surface the low-poly implies: the source subdivided smooth, sliced instead of its facets, so the rings come
        # out smooth and the quads between them flat. Plain subdivision shrinks it (her crown 7 mm lower), so its cage is
        # first moved, three times over, by how far the smooth surface misses each of her vertices: the smooth surface then
        # passes through her own vertices and only the flat facets between them round off. The paint is still baked from
        # the source itself.)
        cage = src.copy()
        cage.data = src.data.copy()
        scene.collection.objects.link(cage)
        ORIG = [v.co.copy() for v in src.data.vertices]
        sm = cage.modifiers.new('slice-smooth', 'SUBSURF')
        sm.levels = sm.render_levels = SMOOTH
        for _ in range(3):
            tb = bmesh.new()
            tb.from_object(cage, bpy.context.evaluated_depsgraph_get())
            tv = BVHTree.FromBMesh(tb)
            for v, p0 in zip(cage.data.vertices, ORIG):
                loc = tv.find_nearest(p0)[0]
                v.co += p0 - loc
            tb.free()
            cage.data.update()
        bm.from_object(cage, bpy.context.evaluated_depsgraph_get())
        bpy.data.objects.remove(cage)
    else:
        bm.from_mesh(src.data)
    bm.transform(src.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    BVH = BVHTree.FromBMesh(bm)
    V = np.array([v.co[:] for v in bm.verts])
    EV = np.array([[e.verts[0].index, e.verts[1].index] for e in bm.edges])
    FE = [[e.index for e in f.edges] for f in bm.faces]
    EF = [[f.index for f in e.link_faces] for e in bm.edges]
    ZMIN, ZMAX = V[:, 2].min(), V[:, 2].max()
    SYM = np.abs(np.sort(V[:, 1]) + np.sort(V[:, 1])[::-1]).max() < 1e-3  # (a model symmetric across y = 0)
    log('source', SRC, len(V), 'verts; height', round(ZMAX - ZMIN, 4), '; symmetric' if SYM else '; not symmetric')

    # ---- 1. layers
    def slice_at(z):
        if np.any(np.abs(V[:, 2] - z) < 1e-7):
            z += 3e-7
        a = V[EV[:, 0], 2] - z
        b = V[EV[:, 1], 2] - z
        cross = np.nonzero(a * b < 0)[0]
        pt = {}
        for ei in cross:
            t = a[ei] / (a[ei] - b[ei])
            pt[int(ei)] = V[EV[ei, 0]] + (V[EV[ei, 1]] - V[EV[ei, 0]]) * t
        nbr = defaultdict(list)
        faces = {f for ei in pt for f in EF[ei]}
        for fi in faces:
            es = [e for e in FE[fi] if e in pt]
            if len(es) == 2:
                nbr[es[0]].append(es[1])
                nbr[es[1]].append(es[0])
        loops, seen = [], set()
        for e0 in pt:
            if e0 in seen:
                continue
            loop, prev, cur = [e0], None, e0
            seen.add(e0)
            while True:
                nx = [n for n in nbr[cur] if n != prev]
                if not nx:
                    break
                prev, cur = cur, nx[0]
                if cur == e0 or cur in seen:  # (cur in seen: a non-manifold source; never walk round forever)
                    break
                seen.add(cur)
                loop.append(cur)
            P = np.array([pt[e] for e in loop])
            P[:, 2] = z
            if len(P) < 3:
                continue
            area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
            if area < 0:
                P = P[::-1]
            per = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum()
            if per > 0.6 * E:  # (slivers dropped: a toe tip grazing the lowest cut; a finger is several times this)
                loops.append(P)
        return z, loops

    def levelled():
        # level 0, the measurements: the top and bottom; just above and below each place an outline splits, merges or ends;
        # each part's widest and narrowest. Then each level halves every gap whose middle departs from its ends' blend by over
        # its error (T1, halved each level), and a gap over GMAX always at level 1. No two layers closer than MINGAP.
        PZ = np.arange(ZMAX - 0.001, ZMIN + 0.001, -PROBE)
        SIG = []
        for z in PZ:
            _, loops = slice_at(z)
            SIG.append([(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum(), P.mean(0)[:2]) for P in loops])
        cand = [(0, PZ[0]), (0, PZ[-1])]
        for i in range(len(PZ) - 1):
            if len(SIG[i]) != len(SIG[i + 1]):
                ze = (PZ[i] + PZ[i + 1]) / 2
                cand += [(1, min(PZ[0], ze + MINGAP / 2)), (1, max(PZ[-1], ze - MINGAP / 2))]
        # (each part followed down the probes, nearest middle to nearest middle; its perimeter's turning points that stand
        # out by 3% within 2 cm either way)
        tracks, prev = [], []
        for i, sg in enumerate(SIG):
            cur = []
            for per, cen in sg:
                best = None
                for tid, pc in prev:
                    d = np.linalg.norm(cen - pc)
                    if d < 0.03 and (best is None or d < best[0]):
                        best = (d, tid)
                if best is None:
                    tracks.append([])
                    tid = len(tracks) - 1
                else:
                    tid = best[1]
                tracks[tid].append((i, per))
                cur.append((tid, cen))
            prev = cur
        W = int(round(0.02 / PROBE))
        for tr in tracks:
            pers = np.array([p for _, p in tr])
            for k in range(W, len(tr) - W):
                win = pers[k - W:k + W + 1]
                if pers[k] in (win.max(), win.min()) and abs(pers[k] - pers[k - W]) > 0.03 * pers[k] and abs(pers[k] - pers[k + W]) > 0.03 * pers[k]:
                    cand.append((2, PZ[tr[k][0]]))
        cand.sort(key=lambda c: (c[0], -c[1]))
        chosen = []
        for pr, z in cand:
            if all(abs(z - c) >= MINGAP for c, _ in chosen):
                chosen.append((z, 0))
        def at(z):
            return SIG[int(np.argmin(np.abs(PZ - z)))]
        def err(za, zb):
            zm = (za + zb) / 2
            A, B, M = at(za), at(zb), at(zm)
            if not (len(A) == len(B) == len(M)) or not M:
                return 9.0
            e = 0.0
            for per, cen in M:
                pa, ca = min(A, key=lambda x: np.linalg.norm(x[1] - cen))
                pb, cb = min(B, key=lambda x: np.linalg.norm(x[1] - cen))
                e = max(e, abs(per - (pa + pb) / 2) / (2 * math.pi), float(np.linalg.norm(cen - (ca + cb) / 2)))
            return e
        for L in range(1, LEVELS + 1):
            zs = sorted((z for z, _ in chosen), reverse=True)
            tol = T1 / 2 ** (L - 1)
            new = []
            for za, zb in zip(zs, zs[1:]):
                if za - zb < 2 * MINGAP:
                    continue
                if err(za, zb) > tol or (L == 1 and za - zb > GMAX):
                    new.append(((za + zb) / 2, L))
            chosen += new
            # (a long gap split again at the same level until under GMAX)
            while L == 1:
                zs = sorted((z for z, _ in chosen), reverse=True)
                more = [((za + zb) / 2, 1) for za, zb in zip(zs, zs[1:]) if za - zb > GMAX]
                if not more:
                    break
                chosen += more
        chosen.sort(key=lambda c: -c[0])
        log('levelled layers:', {L: sum(1 for _, l in chosen if l == L) for L in range(LEVELS + 1)})
        return [z for z, l in chosen if l <= MAXLEVEL], [l for z, l in chosen if l <= MAXLEVEL]
    # ---- 3. rings
    out = bmesh.new()
    LV = out.verts.layers.int.new('level')
    RG = out.verts.layers.int.new('ring')  # (1: a ring vertex, kept on its layer by the flattening)
    SRCL = out.faces.layers.int.new('src')  # (where a face came from: 0 a part's quads, 1 a zipper's triangles, 2 a cap, 3 a join, 4 a fold split)
    CUR = {'level': 0, 'gap': 0.025, 'ring': 0, 'src': 0}
    def nv(p):
        v = out.verts.new(p)
        v[LV] = CUR['level']
        v[RG] = CUR['ring']
        return v
    def resample(P, n, cross, prev=None):
        # (prev: the ring above in the same part - this one turned to line up with it, so the columns run straight down a
        # slanted limb instead of following its front-most point from side to side)
        if prev is not None and not cross:
            seg = np.roll(P, -1, 0) - P
            L = np.linalg.norm(seg, axis=1)
            per = L.sum()
            Q = prev - prev.mean(0)
            best = None
            for s0 in np.linspace(0, per, 96, endpoint=False):
                R = resample_at(P, n, s0)
                d = (((R - R.mean(0)) - Q) ** 2).sum()
                if best is None or d < best[0]:
                    best = (d, s0)
            return resample_at(P, n, best[1])
        return resample_at(P, n, None, cross)
    def resample_at(P, n, s0=None, cross=False):
        seg = np.roll(P, -1, 0) - P
        L = np.linalg.norm(seg, axis=1)
        cum = np.concatenate([[0], np.cumsum(L)])
        per = cum[-1]
        if s0 is not None:
            pass
        elif cross:
            # (the front of the middle line: where the outline crosses y = 0 furthest forward)
            best = None
            for i in range(len(P)):
                y0, y1 = P[i, 1], P[(i + 1) % len(P), 1]
                if (y0 <= 0 < y1) or (y1 <= 0 < y0):
                    t = y0 / (y0 - y1)
                    x = P[i, 0] + (P[(i + 1) % len(P), 0] - P[i, 0]) * t
                    if best is None or x > best[0]:
                        best = (x, cum[i] + L[i] * t)
            s0 = best[1] if best else 0.0
        else:
            i = int(np.argmax(P[:, 0]))
            s0 = cum[i]
        out_ = []
        for j in range(n):
            s = (s0 + per * j / n) % per
            i = int(np.searchsorted(cum, s, side='right') - 1)
            i = min(i, len(P) - 1)
            t = (s - cum[i]) / max(L[i], 1e-12)
            out_.append(P[i] + seg[i] * t)
        return np.array(out_)
    # ---- 4. joining
    def face(vs):
        vs = [v for i, v in enumerate(vs) if v is not vs[i - 1]]
        if len(vs) >= 3 and len(set(vs)) == len(vs):
            try:
                f = out.faces.new(vs)
                f[SRCL] = CUR['src']
            except ValueError:
                pass
    def cumt(R):
        P = np.array([v.co[:] for v in R])
        L = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        return np.concatenate([[0], np.cumsum(L)]) / max(L.sum(), 1e-12)
    def zipper(A, B, rot=True):
        # (A the upper loop, B the lower, both counter-clockwise from above; B turned to start nearest A's first, in 3D -
        # unless rot is off: a part's rings are already lined up, and its seam column must stay a column)
        if rot:
            a0 = np.array(A[0].co[:])
            j0 = int(np.argmin([np.linalg.norm(np.array(v.co[:]) - a0) for v in B]))
            B = B[j0:] + B[:j0]
        if len(A) == len(B):
            for i in range(len(A)):
                face([A[i], A[(i + 1) % len(A)], B[(i + 1) % len(B)], B[i]])
            return
        src0 = CUR['src']
        CUR['src'] = 1 if src0 == 0 else src0
        ta, tb = cumt(A), cumt(B)
        i = j = 0
        m, n = len(A), len(B)
        while i < m or j < n:
            if j >= n or (i < m and ta[i + 1] <= tb[j + 1]):
                face([A[i % m], A[(i + 1) % m], B[j % n]])
                i += 1
            else:
                face([A[i % m], B[(j + 1) % n], B[j % n]])
                j += 1
        CUR['src'] = src0
    CHORD = {}
    CHORD_N = {}  # (a chord's own vertex count, where a join asks for more than its length gives)
    CHORD_DIR = []
    def chord(a, b, d):
        key = (min(id(a), id(b)), max(id(a), id(b)))
        if key not in CHORD:
            pa, pb = np.array(a.co[:]), np.array(b.co[:])
            c = CHORD_N.get(key, max(0, int(round(np.linalg.norm(pb - pa) / E)) - 1))
            vs = [nv(pa + (pb - pa) * (k + 1) / (c + 1)) for k in range(c)]
            CHORD[key] = (a, vs)
            for v in vs:
                CHORD_DIR.append((v, d, CUR['gap']))
        first, vs = CHORD[key]
        return list(vs) if first is a else list(reversed(vs))
    def share(U, Ls, d):
        # U's ring shared among the outlines Ls (each vertex to the nearest); returns each one's closed loop
        n = len(U)
        D = np.array([[np.sqrt(((C[l]['pts'][:, :2] - np.array(v.co[:2])) ** 2).sum(1)).min() for l in Ls] for v in U])
        lab = list(np.argmin(D, axis=1))
        for _ in range(2):  # (a lone vertex takes its neighbours' side)
            lab = [lab[i - 1] if lab[i - 1] == lab[(i + 1) % n] != lab[i] else lab[i] for i in range(n)]
        for li in range(len(Ls)):
            if li not in lab:
                # (an outline no vertex went to: the vertices nearest it, if that leaves every other a share)
                order = np.argsort(D[:, li])
                for i in order[:3]:
                    cnt = lab.count(lab[i])
                    if cnt > 2:
                        lab[i] = li
        starts = [i for i in range(n) if lab[i] != lab[i - 1]]
        if not starts:
            return {Ls[lab[0]]: list(U)}
        runs = [(lab[s], s, starts[(k + 1) % len(starts)]) for k, s in enumerate(starts)]
        loops = {}
        for li in set(lab):
            mine = [r for r in runs if r[0] == li]
            lp = []
            for k, (_, s, e) in enumerate(mine):
                arc = []
                i = s
                while True:
                    arc.append(U[i])
                    if i == e:
                        break
                    i = (i + 1) % n
                lp += arc
                nxt = mine[(k + 1) % len(mine)][1]
                lp += chord(U[e], U[nxt], d)
            loops[Ls[li]] = lp
        return loops
    def cap(R, d):
        # (an end: rings set in toward the middle and dropped onto the skin beyond the outline - under it for an end below, a
        # sole or a fingertip; over it for an end above, the crown - then its middle on the skin too)
        P = np.array([v.co[:] for v in R])
        cen = P.mean(0)
        hstep = CUR['gap']
        dv = Vector(tuple(d)) if hasattr(d, '__len__') else Vector((0, 0, d))  # (along the part's own axis with AXIS)
        dv.normalize()
        def drop(q):
            hit = BVH.ray_cast(Vector(q), dv, hstep * 1.2)
            return hit[0] if hit[0] is not None else Vector(q) + dv * 0.3 * hstep
        # (two inner rings, at two thirds and one third of the way in, each dropped onto the skin: a dome, not facets)
        I1 = [nv(drop(cen + (p - cen) * 0.67)) for p in P]
        I2 = [nv(drop(cen + (p - cen) * 0.33)) for p in P]
        c = nv(drop(cen))
        n = len(R)
        for i in range(n):
            face([R[i], R[(i + 1) % n], I1[(i + 1) % n], I1[i]])
            face([I1[i], I1[(i + 1) % n], I2[(i + 1) % n], I2[i]])
        if QCAPS and n == 4:
            # (a ring of four ends in one quad: two quads round a middle would share both corners, and splitting both on
            # the same diagonal laid four triangles on one edge)
            face([I2[0], I2[1], I2[2], I2[3]])
            bmesh.ops.delete(out, geom=[c], context='VERTS')
        elif QCAPS and n % 2 == 0:
            # (the tip in quads: each pair of the inner ring's edges with the middle, a pole of n/2)
            for i in range(0, n, 2):
                face([I2[i], I2[i + 1], I2[(i + 2) % n], c])
        else:
            for i in range(n):
                face([I2[i], I2[(i + 1) % n], c])

    PARTS = int(OPT.get('parts', 1 if LEVELS else 0))  # (levelled layers chosen per part; parts=0: whole-body layers)
    if not PARTS:
        if LEVELS:
            ZS, ZLEVEL = levelled()
            ZS, ZLEVEL = np.array(ZS), ZLEVEL
        else:
            K = max(2, int(round((ZMAX - ZMIN) / H)) + 1)
            ZS = np.linspace(ZMAX - 0.001, ZMIN + 0.001, K)  # (top down)
            ZLEVEL = [0] * K
        K = len(ZS)
        GAP = [float(ZS[k] - ZS[k + 1]) for k in range(K - 1)]
        C = []  # outlines: dict(layer, pts, per, cen, cross)
        LAY = []
        for k, z in enumerate(ZS):
            z, loops = slice_at(z)
            ids = []
            for P in loops:
                per = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum()
                C.append(dict(layer=k, z=z, pts=P, per=per, cen=P.mean(0),
                              cross=bool(SYM and P[:, 1].min() < -1e-4 and P[:, 1].max() > 1e-4)))
                ids.append(len(C) - 1)
            LAY.append(ids)
        log( K, 'layers, gaps', round(min(GAP), 4), '-', round(max(GAP), 4), 'm;', len(C), 'outlines; most in a layer', max(len(l) for l in LAY))

        # ---- 2. matching layer to layer
        def inside(p, P):
            x, y = p[0], p[1]
            xs, ys = P[:, 0], P[:, 1]
            x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
            c = ((ys > y) != (y2 > y)) & (x < (x2 - xs) * (y - ys) / np.where(y2 - ys == 0, 1e-30, y2 - ys) + xs)
            return bool(np.count_nonzero(c) % 2)
        def pdist(a, b):
            A, B = C[a]['pts'][:, :2], C[b]['pts'][:, :2]
            if inside(C[b]['cen'], C[a]['pts']) or inside(C[a]['cen'], C[b]['pts']):
                return 0.0
            d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
            return float(d.min())
        GROUPS = []  # per layer pair: list of (uppers, lowers)
        for k in range(K - 1):
            up, lo = LAY[k], LAY[k + 1]
            rel = {(a, b) for a in up for b in lo if pdist(a, b) <= 1.5 * GAP[k]}
            def comps(rel):
                par = {}
                def f(x):
                    while par.setdefault(x, x) != x:
                        x = par[x]
                    return x
                for a, b in rel:
                    par[f(('u', a))] = f(('l', b))
                g = defaultdict(lambda: ([], []))
                for a in up:
                    r = f(('u', a))
                    g[r][0].append(a)
                for b in lo:
                    r = f(('l', b))
                    g[r][1].append(b)
                return list(g.values())
            gs = comps(rel)
            if any(len(u) > 1 and len(l) > 1 for u, l in gs):
                # (many to many: each lower keeps only its nearest upper)
                best = {}
                for a, b in rel:
                    d = pdist(a, b)
                    if b not in best or d < best[b][0]:
                        best[b] = (d, a)
                rel = {(a, b) for b, (d, a) in best.items()}
                gs = comps(rel)
            GROUPS.append(gs)
        # tubes: runs of one-to-one matches
        child, parent = {}, {}
        for gs in GROUPS:
            for u, l in gs:
                if len(u) == 1 and len(l) == 1:
                    child[u[0]] = l[0]
                    parent[l[0]] = u[0]
        N = {}
        for c in range(len(C)):
            if c in parent:
                continue
            run = [c]
            while run[-1] in child:
                run.append(child[run[-1]])
            pers = sorted(C[i]['per'] for i in run)
            n = max(MINV, int(round(pers[len(pers) // 2] / E)))
            n += n % 2
            for i in run:
                N[i] = n

        RING = {}
        for c, o in enumerate(C):
            pts = resample(o['pts'], N[c], o['cross'])
            if o['cross']:
                pts[0, 1] = 0.0
                pts[len(pts) // 2, 1] = 0.0
            CUR['level'] = ZLEVEL[o['layer']]
            RING[c] = [nv(p) for p in pts]

        stats = defaultdict(int)
        # (in a split or merge, a piece under GRAZE of the one outline's perimeter is the cut grazing a bump - a toe tip at the
        # floor - not a part: it is dropped, and whatever follows from it; a finger is about a fifth of its hand)
        GRAZE = 0.1
        DROP = set()
        for k, gs in enumerate(GROUPS):
            CUR['gap'] = GAP[k]
            for u0, l0 in gs:
                u = [c for c in u0 if c not in DROP]
                l = [c for c in l0 if c not in DROP]
                if u0 and not u:
                    DROP.update(l)
                    continue
                if len(u) == 1 and len(l) > 1:
                    g = [c for c in l if C[c]['per'] < GRAZE * C[u[0]]['per']]
                    DROP.update(g)
                    l = [c for c in l if c not in g]
                elif len(l) == 1 and len(u) > 1:
                    g = [c for c in u if C[c]['per'] < GRAZE * C[l[0]]['per']]
                    DROP.update(g)
                    u = [c for c in u if c not in g]
                CUR['level'] = ZLEVEL[k] if u else ZLEVEL[k + 1]
                if len(u) == 1 and len(l) == 1:
                    zipper(RING[u[0]], RING[l[0]])
                    stats['tube'] += 1
                elif len(u) == 1 and len(l) == 0:
                    cap(RING[u[0]], -1)
                    stats['end below'] += 1
                elif len(u) == 0 and len(l) == 1:
                    cap(RING[l[0]], 1)
                    stats['end above'] += 1
                elif len(u) == 1:
                    for lc, lp in share(RING[u[0]], l, -1).items():
                        zipper(lp, RING[lc])
                    stats['split'] += 1
                elif len(l) == 1:
                    for uc, lp in share(RING[l[0]], u, 1).items():
                        zipper(RING[uc], lp)
                    stats['merge'] += 1
        CUR['gap'], CUR['level'] = GAP[0], ZLEVEL[0]
        for c in LAY[0]:
            if c not in DROP:
                cap(RING[c], 1)
        CUR['gap'], CUR['level'] = GAP[-1], ZLEVEL[-1]
        for c in LAY[-1]:
            if c not in DROP:
                cap(RING[c], -1)
        log('joins', dict(stats), '; chords', len(CHORD), '; grazes dropped', len(DROP))
        # (a chord settled onto the skin under it, for a split, or over it, for a merge: the crotch, the armpit, between fingers)
        for v, d, g in CHORD_DIR:
            hit = BVH.ray_cast(v.co, Vector((0, 0, d)), g * 1.2)
            if hit[0] is not None:
                v.co = hit[0]

    else:
        # ---- per part (owner, 2026-12-05: "How do we define the parts though?" ... "that sounds like a great plan"): the parts
        # are the tubes the cuts find. Followed down probe cuts every PROBE, an outline runs on until it splits, merges or ends;
        # each run is a part (her head-neck-trunk to the armpits, each arm, the trunk to the crotch, each leg, each hand, each
        # finger). Each part picks its own layers - level 0 its own ends and its own widest and narrowest, then its own fill -
        # so a finger's layers stay in the finger. Parts meet only at their events, joined as before (one ring shared out, the
        # gaps closed by chords).
        def inside2(p, P):
            x, y = p[0], p[1]
            xs, ys = P[:, 0], P[:, 1]
            x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
            c = ((ys > y) != (y2 > y)) & (x < (x2 - xs) * (y - ys) / np.where(y2 - ys == 0, 1e-30, y2 - ys) + xs)
            return bool(np.count_nonzero(c) % 2)
        def pd(A, B):
            if inside2(B.mean(0), A) or inside2(A.mean(0), B):
                return 0.0
            return float(np.sqrt(((A[:, None, :2] - B[None, :, :2]) ** 2).sum(-1)).min())
        PZ = np.arange(ZMAX - 0.001, ZMIN + 0.001, -PROBE)
        PO = []
        for z in PZ:
            _, loops = slice_at(z)
            PO.append([dict(pts=P, per=float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum()), cen=P.mean(0),
                            cross=bool(SYM and P[:, 1].min() < -1e-4 and P[:, 1].max() > 1e-4)) for P in loops])
        # tubes: each a run of (probe, outline); events: (parent tubes, child tubes)
        TUBES, EVENTS = [], []
        def new_tube(parents):
            TUBES.append(dict(run=[], parents=list(parents), children=[]))
            return len(TUBES) - 1
        owner = {}
        for j, o in enumerate(PO[0]):
            t = new_tube([])
            TUBES[t]['run'].append((0, j))
            owner[(0, j)] = t
        for i in range(1, len(PZ)):
            up, lo = PO[i - 1], PO[i]
            rel = {(a, b) for a in range(len(up)) for b in range(len(lo)) if pd(up[a]['pts'], lo[b]['pts']) <= 3 * PROBE}
            def comps(rel):
                par = {}
                def f(x):
                    while par.setdefault(x, x) != x:
                        x = par[x]
                    return x
                for a, b in rel:
                    par[f(('u', a))] = f(('l', b))
                g = defaultdict(lambda: ([], []))
                for a in range(len(up)):
                    g[f(('u', a))][0].append(a)
                for b in range(len(lo)):
                    g[f(('l', b))][1].append(b)
                return list(g.values())
            gs = comps(rel)
            if any(len(u) > 1 and len(l) > 1 for u, l in gs):
                best = {}
                for a, b in rel:
                    d = pd(up[a]['pts'], lo[b]['pts'])
                    if b not in best or d < best[b][0]:
                        best[b] = (d, a)
                rel = {(a, b) for b, (d, a) in best.items()}
                gs = comps(rel)
            for u, l in gs:
                if len(u) == 1 and len(l) == 1:
                    t = owner[(i - 1, u[0])]
                    TUBES[t]['run'].append((i, l[0]))
                    owner[(i, l[0])] = t
                    continue
                pts = [owner[(i - 1, a)] for a in u]
                kids = []
                for b in l:
                    t = new_tube(pts)
                    TUBES[t]['run'].append((i, b))
                    owner[(i, b)] = t
                    kids.append(t)
                for t in pts:
                    TUBES[t]['children'] = kids
                if pts and kids:
                    EVENTS.append((pts, kids))
        # grazes: at a split a child under GRAZE of its parent's perimeter (a toe tip at the floor) dropped with all below it;
        # at a merge likewise a parent under GRAZE of the child
        GRAZE = 0.1
        DROP = set()
        def per_end(t, last):
            i, j = TUBES[t]['run'][-1 if last else 0]
            return PO[i][j]['per']
        def drop(t):
            if t in DROP:
                return
            DROP.add(t)
            for c in TUBES[t]['children']:
                if all(p in DROP for p in TUBES[c]['parents']):
                    drop(c)
        for pts, kids in EVENTS:
            if len(pts) == 1:
                for c in kids:
                    if per_end(c, False) < GRAZE * per_end(pts[0], True):
                        drop(c)
            elif len(kids) == 1:
                for p_ in pts:
                    if per_end(p_, True) < GRAZE * per_end(kids[0], False):
                        DROP.add(p_)
        log('parts:', len(TUBES) - len(DROP), 'tubes,', len(EVENTS), 'events,', len(DROP), 'grazes dropped')
        # each tube's layers
        def tube_layers(t):
            run = TUBES[t]['run']
            T = len(run)
            per = np.array([PO[i][j]['per'] for i, j in run])
            cen = np.array([PO[i][j]['cen'][:2] for i, j in run])
            gapk = int(round(MINGAP / PROBE))
            if T <= gapk:
                return [(T // 2, 0)]
            off = min(gapk // 2, (T - 1) // 2)
            chosen = {off: 0, T - 1 - off: 0}
            W = int(round(0.02 / PROBE))
            for k in range(max(W, off), min(T - W, T - off)):
                win = per[k - W:k + W + 1]
                if per[k] in (win.max(), win.min()) and abs(per[k] - per[k - W]) > 0.03 * per[k] and abs(per[k] - per[k + W]) > 0.03 * per[k]:
                    if all(abs(k - c) >= gapk for c in chosen):
                        chosen[k] = 0
            def err(a, b):
                m = (a + b) // 2
                return max(abs(per[m] - (per[a] + per[b]) / 2) / (2 * math.pi), float(np.linalg.norm(cen[m] - (cen[a] + cen[b]) / 2)))
            gmaxk = int(round(GMAX / PROBE))
            for L in range(1, LEVELS + 1):
                tol = T1 / 2 ** (L - 1)
                while True:
                    ks = sorted(chosen)
                    new = [((a + b) // 2) for a, b in zip(ks, ks[1:]) if b - a >= 2 * gapk and (err(a, b) > tol or (L == 1 and b - a > gmaxk))]
                    new = [k for k in new if k not in chosen]
                    if not new:
                        break
                    for k in new:
                        chosen[k] = L
                    if L > 1:
                        break
            return sorted((k, l) for k, l in chosen.items() if l <= MAXLEVEL)
        def share2(U, Lpts, d, want=None):
            # (as share(): U's ring shared out among the outlines Lpts, each vertex to the nearest; each one's closed loop.
            # want: the ring count each outline's own size asks for - its chords then get the vertices its share lacks, so
            # a child keeps its density and the join still zips in quads)
            n = len(U)
            D = np.array([[np.sqrt(((P[:, :2] - np.array(v.co[:2])) ** 2).sum(1)).min() for P in Lpts] for v in U])
            lab = list(np.argmin(D, axis=1))
            for _ in range(2):
                lab = [lab[i - 1] if lab[i - 1] == lab[(i + 1) % n] != lab[i] else lab[i] for i in range(n)]
            for li in range(len(Lpts)):
                if li not in lab:
                    for i in np.argsort(D[:, li])[:3]:
                        if lab.count(lab[i]) > 2:
                            lab[i] = li
            starts = [i for i in range(n) if lab[i] != lab[i - 1]]
            if not starts:
                return {lab[0]: list(U)}
            runs = [(lab[s], s, starts[(k + 1) % len(starts)]) for k, s in enumerate(starts)]
            if want is not None:
                arc, chs = defaultdict(int), defaultdict(list)
                for li in set(lab):
                    mine = [r for r in runs if r[0] == li]
                    for k, (_, s_, e_) in enumerate(mine):
                        arc[li] += (e_ - s_) % n + 1
                        a_, b_ = U[e_], U[mine[(k + 1) % len(mine)][1]]
                        chs[li].append((min(id(a_), id(b_)), max(id(a_), id(b_)), a_, b_))
                need = {}
                for li in set(lab):
                    base = [max(0, int(round((a_.co - b_.co).length / E)) - 1) for _, _, a_, b_ in chs[li]]
                    short = want[li] - arc[li] - sum(base)
                    per_ch = max(0, int(math.ceil(short / max(1, len(chs[li])))))
                    for (k1, k2, a_, b_), b0 in zip(chs[li], base):
                        # (a shared chord takes the smaller of its two sides' asks, and no denser than half the edge length:
                        # more bunched the joins up and folded their quads)
                        cap_ = max(b0, int((a_.co - b_.co).length / (0.5 * E)) - 1)
                        want_c = min(b0 + per_ch, cap_)
                        need[(k1, k2)] = min(need[(k1, k2)], want_c) if (k1, k2) in need else want_c
                for key, c in need.items():
                    if key not in CHORD:
                        CHORD_N[key] = c
            loops = {}
            for li in set(lab):
                mine = [r for r in runs if r[0] == li]
                lp = []
                for k, (_, s, e) in enumerate(mine):
                    i = s
                    while True:
                        lp.append(U[i])
                        if i == e:
                            break
                        i = (i + 1) % n
                    lp += chord(U[e], U[mine[(k + 1) % len(mine)][1]], d)
                loops[li] = lp
            return loops
        RINGS, SEAMCOL, JOINLOOP = {}, {}, {}
        nl = defaultdict(int)
        def plane_basis(nrm):
            a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
            u = a - a.dot(nrm) * nrm
            u /= np.linalg.norm(u)
            return u, np.cross(nrm, u)
        def slice_plane(p, nrm):
            # (the source cut by the plane through p square to nrm: closed loops, counter-clockwise seen from along nrm)
            d = (V - p) @ nrm
            if np.any(np.abs(d) < 1e-7):
                p = p + nrm * 3e-7
                d = (V - p) @ nrm
            a, b = d[EV[:, 0]], d[EV[:, 1]]
            cross_ = np.nonzero(a * b < 0)[0]
            pt = {}
            for ei in cross_:
                t = a[ei] / (a[ei] - b[ei])
                pt[int(ei)] = V[EV[ei, 0]] + (V[EV[ei, 1]] - V[EV[ei, 0]]) * t
            nbr = defaultdict(list)
            for fi in {f for ei in pt for f in EF[ei]}:
                es = [e for e in FE[fi] if e in pt]
                if len(es) == 2:
                    nbr[es[0]].append(es[1])
                    nbr[es[1]].append(es[0])
            u, v = plane_basis(nrm)
            loops, seen = [], set()
            for e0 in pt:
                if e0 in seen:
                    continue
                loop, prev, cur = [e0], None, e0
                seen.add(e0)
                while True:
                    nx = [n_ for n_ in nbr[cur] if n_ != prev]
                    if not nx:
                        break
                    prev, cur = cur, nx[0]
                    if cur == e0 or cur in seen:  # (a non-manifold source; never walk round forever)
                        break
                    seen.add(cur)
                    loop.append(cur)
                P = np.array([pt[e] for e in loop])
                if len(P) < 3:
                    continue
                P2 = np.stack([(P - p) @ u, (P - p) @ v], 1)
                area = 0.5 * np.sum(P2[:, 0] * np.roll(P2[:, 1], -1) - np.roll(P2[:, 0], -1) * P2[:, 1])
                if area < 0:
                    P, P2 = P[::-1], P2[::-1]
                loops.append((P, P2))
            return loops
        def centreline(t):
            # (the part's middle at each probe, smoothed over a few cm so a short finger's wobble doesn't steer its cuts; the
            # tangent pointing up the part)
            run = TUBES[t]['run']
            C3 = np.array([PO[i][j]['cen'] for i, j in run])
            w = max(1, min(8, len(run) // 4))
            S = np.array([C3[max(0, k - w):k + w + 1].mean(0) for k in range(len(run))])
            T = np.zeros_like(S)
            for k in range(len(run)):
                a_, b_ = S[max(0, k - w)], S[min(len(run) - 1, k + w)]
                tv = a_ - b_
                T[k] = tv / np.linalg.norm(tv) if np.linalg.norm(tv) > 1e-9 else np.array([0, 0, 1.0])
            return S, T
        EASE = 0.03  # (m: a cut eases from square to the part back to level over this distance from a joined end)
        ZUP = np.array([0, 0, 1.0])
        def station_ring(t, k, n, prev, ease_top, ease_bot, S, T, first):
            # the ring for probe k of tube t: by default the level outline; with AXIS the cut square to the part's own middle
            # line (eased level toward a joined end); the loop round the part's middle point, kept only if its size is the
            # level outline's or smaller (a cut taking in the trunk with the arm is rejected) and it doesn't cross the ring above
            run = TUBES[t]['run']
            i, j = run[k]
            o = PO[i][j]
            P, cross_ = o['pts'], o['cross']
            nrm = ZUP
            if AXIS and not o['cross']:  # (the limbs only: the trunk and head stay level - a tilted cut there stepped over her nose)
                dz = PROBE * min(k if ease_top else 10 ** 6, (len(run) - 1 - k) if ease_bot else 10 ** 6)
                w = min(1.0, dz / EASE)
                for _ in range(4):
                    if w <= 0.01:
                        break
                    cand = ZUP * (1 - w) + T[k] * w
                    cand /= np.linalg.norm(cand)
                    best = None
                    for P3, P2 in slice_plane(S[k], cand):
                        if inside2(np.zeros(2), P2):
                            per = float(np.linalg.norm(np.roll(P3, -1, 0) - P3, axis=1).sum())
                            if best is None or per < best[0]:
                                best = (per, P3)
                    ok = best is not None and 0.3 * o['per'] < best[0] < 1.15 * o['per']
                    if ok and prev is not None:
                        # (no crossing: this ring wholly below the ring above's plane, the ring above wholly above this one's)
                        pa, na = prev['p'], prev['n']
                        ok = np.all((best[1] - pa) @ na < 0) and np.all((prev['pts'] - S[k]) @ cand > 0)
                    if ok:
                        P, nrm = best[1], cand
                        cross_ = bool(SYM and P[:, 1].min() < -1e-4 and P[:, 1].max() > 1e-4)
                        break
                    w *= 0.5
            if first and not cross_:
                # (a part's first ring starts at its back, so its seam runs down the back)
                seg = np.roll(P, -1, 0) - P
                cum = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
                pts = resample_at(P, n, cum[int(np.argmin(P[:, 0]))])
            else:
                pts = resample(P, n, cross_, None if prev is None else prev['pts'])
            if CORNERS:
                # (each ring vertex onto the nearest of the outline's own facet corners within 0.4 of its spacing - strongest
                # corners first, one vertex to a corner - so quads lie along her facets; the middle line's vertices stay)
                tin = np.roll(P, -1, 0) - P
                tout = P - np.roll(P, 1, 0)
                cosang = (tin * tout).sum(1) / np.maximum(np.linalg.norm(tin, axis=1) * np.linalg.norm(tout, axis=1), 1e-20)
                turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                sp = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1).mean()
                taken = set()
                fixed = {0, len(pts) // 2} if cross_ else set()
                for ci in np.argsort(-turn):
                    if turn[ci] < CORNERS:
                        break
                    d = np.linalg.norm(pts - P[ci], axis=1)
                    for j in np.argsort(d):
                        if d[j] > 0.4 * sp:
                            break
                        if j in taken or j in fixed:
                            continue
                        pts[j] = P[ci]
                        taken.add(j)
                        break
            if cross_:
                pts[0, 1] = 0.0
                pts[len(pts) // 2, 1] = 0.0
            return dict(pts=pts, p=S[k], n=nrm, cross=cross_)
        order = sorted((t for t in range(len(TUBES)) if t not in DROP), key=lambda t: TUBES[t]['run'][0][0])
        NFIX = {}
        for t in order:
            tb = TUBES[t]
            run = tb['run']
            live_par = [p_ for p_ in tb['parents'] if p_ not in DROP]
            live_kid = [c for c in tb['children'] if c not in DROP]
            if t in NFIX:
                n = NFIX[t]
            else:
                pers = sorted(PO[i][j]['per'] for i, j in run)
                n = max(MINV, int(round(pers[len(pers) // 2] / E)))
                n += n % 2
            S, T = centreline(t)
            rs, prev, cross0, ncur, seams = [], None, False, None, []
            for idx, (k, lev) in enumerate(tube_layers(t)):
                nk = n
                o_ = PO[run[k][0]][run[k][1]]
                if VARY and o_['cross']:
                    # (the trunk-and-head part runs from the crown to the armpits: one count from its middle perimeter
                    # (about the neck's) spread its shoulder rings, four times as long, so thin they creased where they
                    # met the arms. Each of its rings takes its own perimeter's count, kept until that is VARY_STEP off.)
                    want = max(MINV, int(round(o_['per'] / E)))
                    want += want % 2
                    if ncur is None or abs(want - ncur) > max(2, VARY_STEP * ncur):
                        ncur = want
                    nk = ncur
                r = station_ring(t, k, nk, prev, bool(live_par), bool(live_kid), S, T, idx == 0)
                prev = r
                seams.append(len(r['pts']) // 2 if r['cross'] else 0)
                if idx == 0:
                    cross0 = r['cross']
                CUR['level'], CUR['ring'] = lev, 1
                rs.append([nv(p) for p in r['pts']])
                CUR['ring'] = 0
                nl[lev] += 1
            RINGS[t] = rs
            SEAMCOL[t] = seams
            tb['axis_end'] = -T[-1] if len(T) else -ZUP
            tb['axis_top'] = T[0] if len(T) else ZUP
            # (with QUADS: each child of a split takes its ring count from its share of this part's last ring, so the join
            # zips in quads; a child through a one-to-one event takes this part's count)
            if QUADS and live_kid:
                if len(live_kid) == 1 and len([p_ for p_ in TUBES[live_kid[0]]['parents'] if p_ not in DROP]) == 1:
                    NFIX[live_kid[0]] = n
                elif len(live_kid) > 1:
                    def own_n(c):
                        pr = sorted(PO[i][j]['per'] for i, j in TUBES[c]['run'])
                        return max(MINV, int(round(pr[len(pr) // 2] / E)))
                    lp = share2(rs[-1], [PO[TUBES[c]['run'][0][0]][TUBES[c]['run'][0][1]]['pts'] for c in live_kid], -1,
                                want=[own_n(c) for c in live_kid])
                    for li, loop in lp.items():
                        c = live_kid[li]
                        JOINLOOP[(t, c)] = loop
                        if len(loop) >= MINV:
                            NFIX[c] = len(loop)
        log('rings by level', dict(sorted(nl.items())), '; axis cuts' if AXIS else '', '; quad joins' if QUADS else '')
        stats = defaultdict(int)
        CUR['gap'] = 0.05  # (a cap's or chord's reach onto the skin: it starts inside the part, so the first skin it meets is its own)
        for t, rs in RINGS.items():
            CUR['level'], CUR['src'] = 0, 0
            for A, B in zip(rs, rs[1:]):
                zipper(A, B, rot=False)
            stats['tube'] += 1
            CUR['src'] = 2
            if not [c for c in TUBES[t]['children'] if c not in DROP]:
                cap(rs[-1], TUBES[t]['axis_end'] if AXIS else -1)
                stats['end below'] += 1
            if not [p_ for p_ in TUBES[t]['parents'] if p_ not in DROP]:
                cap(rs[0], TUBES[t]['axis_top'] if AXIS else 1)
                stats['end above'] += 1
        CUR['src'] = 3
        for pts, kids in EVENTS:
            pts = [p_ for p_ in pts if p_ not in DROP]
            kids = [c for c in kids if c not in DROP]
            if not pts or not kids:
                continue
            if len(pts) == 1 and len(kids) == 1:
                zipper(RINGS[pts[0]][-1], RINGS[kids[0]][0])
                stats['through'] += 1
            elif len(pts) == 1:
                if all((pts[0], c) in JOINLOOP for c in kids):
                    for c in kids:
                        zipper(JOINLOOP[(pts[0], c)], RINGS[c][0])
                else:
                    lp = share2(RINGS[pts[0]][-1], [PO[TUBES[c]['run'][0][0]][TUBES[c]['run'][0][1]]['pts'] for c in kids], -1)
                    for li, loop in lp.items():
                        zipper(loop, RINGS[kids[li]][0])
                stats['split'] += 1
            elif len(kids) == 1:
                lp = share2(RINGS[kids[0]][0], [PO[TUBES[p_]['run'][-1][0]][TUBES[p_]['run'][-1][1]]['pts'] for p_ in pts], 1)
                for li, loop in lp.items():
                    zipper(RINGS[pts[li]][-1], loop)
                stats['merge'] += 1
            else:
                stats['many-to-many (unjoined)'] += 1
        CUR['src'] = 0
        log('joins', dict(stats), '; chords', len(CHORD))
        for v, d, g in CHORD_DIR:
            hit = BVH.ray_cast(v.co, Vector((0, 0, d)), g * 1.2)
            if hit[0] is not None:
                v.co = hit[0]
        # (UV seams: down each part's seam column and round its end rings; the unwrap cuts there)
        if UVT:
            for t, rs in RINGS.items():
                sc = SEAMCOL[t]
                for (A, B), sa, sb in zip(zip(rs, rs[1:]), sc, sc[1:]):
                    e = out.edges.get([A[sa], B[sb]])
                    if e:
                        e.seam = True
                for R in (rs[0], rs[-1]):
                    for i in range(len(R)):
                        e = out.edges.get([R[i], R[(i + 1) % len(R)]])
                        if e:
                            e.seam = True

    # ---- 5. tidy, symmetric, quads
    bmesh.ops.remove_doubles(out, verts=out.verts[:], dist=1e-5)
    bmesh.ops.dissolve_degenerate(out, edges=out.edges[:], dist=1e-6)
    loose = [v for v in out.verts if not v.link_faces]
    bmesh.ops.delete(out, geom=loose, context='VERTS')
    bmesh.ops.recalc_face_normals(out, faces=out.faces[:])
    bmesh.ops.join_triangles(out, faces=[f for f in out.faces if len(f.verts) == 3],
                             angle_face_threshold=math.radians(30), angle_shape_threshold=math.radians(40))
    if SYM:
        # (her left half kept and mirrored onto her right: the two sides copies by construction)
        bmesh.ops.symmetrize(out, input=out.verts[:] + out.edges[:] + out.faces[:], direction='Y', dist=1e-4)
        bmesh.ops.triangulate(out, faces=[f for f in out.faces if len(f.verts) > 4])
        bmesh.ops.recalc_face_normals(out, faces=out.faces[:])
        log('mirrored: her left half onto her right')
    # ---- 5b. flattened: each pass, each vertex to the mean of its quads' corners on their best planes, the source's nearest
    # skin, the pull of the source's skin points on their nearest part of the mesh (so nothing thins), and its neighbours a
    # little; mirrored every pass. The rings slide along the skin; they stay rings.
    def flatten():
        out.verts.ensure_lookup_table()
        out.faces.ensure_lookup_table()
        X = np.array([v.co[:] for v in out.verts])
        n = len(X)
        Q = np.array([[v.index for v in f.verts] for f in out.faces if len(f.verts) == 4])
        if not len(Q) or not ITER:
            return
        FACES = [[v.index for v in f.verts] for f in out.faces]
        NBR = [[e.other_vert(v).index for e in v.link_edges] for v in out.verts]
        deg = np.bincount(Q.ravel(), minlength=n).astype(float)
        if SYM:
            kd = KDTree(n)
            for i, p in enumerate(X):
                kd.insert(p, i)
            kd.balance()
            mate = np.array([kd.find((p[0], -p[1], p[2]))[1] for p in X])
            mid = np.abs(X[:, 1]) < 1e-6
        HER = [v.co.copy() for v in bm.verts] + [f.calc_center_median() for f in bm.faces]
        rg = out.verts.layers.int.get('ring')
        LOCK = np.array([v[rg] == 1 for v in out.verts]) if (rg and LOCKZ) else np.zeros(n, bool)
        Z0 = X[:, 2].copy()
        def folds(X):
            A, B_, C_, D = (X[Q[:, k]] for k in range(4))
            n1, n2 = np.cross(B_ - A, C_ - A), np.cross(C_ - A, D - A)
            c = (n1 * n2).sum(1) / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1), 1e-20)
            return np.degrees(np.arccos(np.clip(c, -1, 1)))
        log('flattening', len(Q), 'quads; folded past 5 deg before', int((folds(X) > 5).sum()))
        for it in range(ITER):
            wp = 1 + it / ITER * WMAX
            P = X[Q]
            c = P.mean(1, keepdims=True)
            Dv = P - c
            _, ev = np.linalg.eigh(np.einsum('qki,qkj->qij', Dv, Dv))
            nrm = ev[:, :, 0]
            proj = P - np.einsum('qki,qi->qk', Dv, nrm)[:, :, None] * nrm[:, None, :]
            acc = np.zeros_like(X)
            np.add.at(acc, Q.ravel(), proj.reshape(-1, 3))
            near = np.array([BVH.find_nearest(Vector(p))[0][:] for p in X])
            lap = np.array([X[nb].mean(0) for nb in NBR])
            if it % 2 == 0:
                bv = BVHTree.FromPolygons([tuple(p) for p in X], FACES)
                pull = np.zeros_like(X)
                cnt = np.zeros(n)
                for h in HER:
                    loc, _, fi, _ = bv.find_nearest(h)
                    d_ = np.array((h - loc)[:])
                    for vi in FACES[fi]:
                        pull[vi] += d_
                        cnt[vi] += 1
                has = (cnt > 0).astype(float)[:, None]
                hp = pull / np.maximum(cnt, 1)[:, None]
            Y = (wp * acc + WSKIN * near + WLAP * lap + WH * has * (X + hp)) / (wp * deg[:, None] + WSKIN + WLAP + WH * has)
            if SYM:
                Y = (Y + Y[mate] * np.array([1.0, -1.0, 1.0])) / 2
                Y[mid, 1] = 0.0
            Y[LOCK, 2] = Z0[LOCK]  # (a ring stays on its layer: it slides round it, never up or down)
            X = Y
        # (the end smoothing: each vertex toward its neighbours' middle along the skin only - not in or out - and back onto
        # the skin, a ring vertex round its layer; evens the spacing, clears small chunking; relax=<passes>)
        for it in range(RELAX):
            lap = np.array([X[nb].mean(0) for nb in NBR])
            Y = X + 0.5 * (lap - X)
            Y = np.array([BVH.find_nearest(Vector(p))[0][:] for p in Y])
            if SYM:
                Y = (Y + Y[mate] * np.array([1.0, -1.0, 1.0])) / 2
                Y[mid, 1] = 0.0
            Y[LOCK, 2] = Z0[LOCK]
            X = Y
        # (the crown and the soles where the source's are)
        z0, z1 = X[:, 2].min(), X[:, 2].max()
        X[:, 2] = ZMIN + (X[:, 2] - z0) * (ZMAX - ZMIN) / (z1 - z0)
        for i, v in enumerate(out.verts):
            v.co = Vector(X[i])
        log('flattened; folded past 5 deg after', int((folds(X) > 5).sum()))
    flatten()
    folded = []
    for f in out.faces:
        if len(f.verts) == 4:
            a, b, c, d = (v.co for v in f.verts)
            n1, n2 = (b - a).cross(c - a), (c - a).cross(d - a)
            if n1.length > 1e-14 and n2.length > 1e-14 and math.degrees(n1.angle(n2)) > SPLIT_DEG:
                folded.append(f)
    for f in bmesh.ops.triangulate(out, faces=folded, quad_method='SHORT_EDGE')['faces']:
        f[SRCL] = 4
    bmesh.ops.recalc_face_normals(out, faces=out.faces[:])
    nonman = sum(1 for e in out.edges if len(e.link_faces) != 2)
    nq = sum(1 for f in out.faces if len(f.verts) == 4)
    log('mesh', len(out.verts), 'verts,', nq, 'quads,', len(out.faces) - nq, 'triangles; split', len(folded),
          'folded; non-manifold edges', nonman)
    me = bpy.data.meshes.new(NAME)
    out.to_mesh(me)
    out.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(NAME, me)
    scene.collection.objects.link(ob)
    if LEVELS:
        # (each level's vertices a vertex group, level_0 .. level_n, for selecting; the attribute 'level' holds the same)
        lv = [d.value for d in me.attributes['level'].data]
        for L in range(LEVELS + 1):
            g = ob.vertex_groups.new(name=f'level_{L}')
            idx = [i for i, x in enumerate(lv) if x == L]
            if idx:
                g.add(idx, 1.0, 'REPLACE')
        log('vertices by level', {L: lv.count(L) for L in range(LEVELS + 1)})

    # ---- 6. UVs and the source's maps baked across
    for o in scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    if OPT.get('uv') == 'frontback':
        frontback_uvs(ob, log)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    if OPT.get('uv') == 'frontback':
        pass
    elif UVT:
        # (each part a strip cut down its seam column, the joins and caps their own islands, packed)
        bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.002)
        bpy.ops.uv.pack_islands(margin=0.003)
    else:
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.004, area_weight=0.0, correct_aspect=True)
    bpy.ops.object.mode_set(mode='OBJECT')
    bake_maps(ob, bfrom, MAT, BAKE, bool(BFROM or PROXIED), RES, log)
    for o in scene.objects:
        o.select_set(False)
    for o in scene.objects:
        o.select_set(False)
    for c in TEMP:
        me_ = c.data
        bpy.data.objects.remove(c)
        bpy.data.meshes.remove(me_)
    return ob


def bake_maps(ob, bfrom, MAT, BAKE=1, surface_normal=False, RES=2048, log=print):
    """Bake bfrom's maps (colour, ORM, normal, as its first material has them) onto ob's UVs, by rays from ob, into a new
    material MAT (ob's materials replaced). surface_normal: a normal map baked from bfrom's own surface when it has none
    (a high). Used by build() and relayout()."""
    scene = bpy.context.scene
    me = ob.data
    me.materials.clear()
    if MAT in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[MAT])
    for r in ('color', 'orm', 'normal'):
        if f'{MAT}_{r}' in bpy.data.images:
            bpy.data.images.remove(bpy.data.images[f'{MAT}_{r}'])
    srcmat = bfrom.material_slots[0].material if bfrom.material_slots else None
    if BAKE and srcmat and srcmat.use_nodes and any(n_.type == 'TEX_IMAGE' for n_ in srcmat.node_tree.nodes):
        texnodes = [n_ for n_ in srcmat.node_tree.nodes if n_.type == 'TEX_IMAGE']
        role = {}
        for n_ in texnodes:
            to = {l.to_node.type for o_ in n_.outputs for l in o_.links}
            role[n_.name] = 'normal' if 'NORMAL_MAP' in to else 'orm' if 'SEPARATE_COLOR' in to else 'color'
        def img(name, noncolor, fill):
            i = bpy.data.images.new(name, RES, RES, alpha=False)
            i.generated_color = fill
            if noncolor:
                i.colorspace_settings.name = 'Non-Color'
            return i
        colsrc = next((n_.image for n_ in texnodes if role[n_.name] == 'color'), None)
        fillc = tuple(np.median(np.array(colsrc.pixels[:]).reshape(-1, 4)[:, :3], axis=0)) if colsrc else (0.5, 0.5, 0.5)
        newimg = {r: img(f'{MAT}_{r}', r != 'color', (*fillc, 1) if r == 'color' else (1, 1, 0, 1) if r == 'orm' else (0.5, 0.5, 1, 1))
                  for r in set(role.values())}
        mat = srcmat.copy()
        mat.name = MAT
        for n_ in mat.node_tree.nodes:
            if n_.type == 'TEX_IMAGE':
                n_.image = newimg[role[n_.name]]
        if surface_normal and 'normal' not in newimg:
            # (a bake source other than the cut one with no normal map - a high: its own surface baked into one, wired in)
            newimg['normal'] = img(f'{MAT}_normal', True, (0.5, 0.5, 1, 1))
            nt_ = mat.node_tree
            tn = nt_.nodes.new('ShaderNodeTexImage')
            tn.image = newimg['normal']
            nm = nt_.nodes.new('ShaderNodeNormalMap')
            nt_.links.new(tn.outputs['Color'], nm.inputs['Color'])
            nt_.links.new(nm.outputs['Normal'], next(n_ for n_ in nt_.nodes if n_.type == 'BSDF_PRINCIPLED').inputs['Normal'])
        me.materials.append(mat)
        bsrc = bfrom.copy()
        bsrc.data = bfrom.data.copy()
        scene.collection.objects.link(bsrc)
        bmat = srcmat.copy()
        bsrc.data.materials.clear()
        bsrc.data.materials.append(bmat)
        bt = bmat.node_tree
        bsdf = next(n_ for n_ in bt.nodes if n_.type == 'BSDF_PRINCIPLED')
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 4
        bk = scene.render.bake
        bk.use_selected_to_active = True
        bk.cage_extrusion = 0.01
        bk.max_ray_distance = 0.04
        bk.margin = 16
        bk.margin_type = 'EXTEND'
        bk.use_clear = True
        for o in scene.objects:
            o.select_set(False)
        bsrc.select_set(True)
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        def target(r):
            nt = mat.node_tree
            t_ = next(n_ for n_ in nt.nodes if n_.type == 'TEX_IMAGE' and n_.image == newimg[r])
            for m_ in nt.nodes:
                m_.select = False
            t_.select = True
            nt.nodes.active = t_
        for r in ('color', 'orm'):
            if r not in newimg:
                continue
            for l in list(bsdf.inputs['Emission Color'].links):
                bt.links.remove(l)
            t_ = next(n_ for n_ in bt.nodes if n_.type == 'TEX_IMAGE' and role.get(n_.name) == r)
            bt.links.new(t_.outputs['Color'], bsdf.inputs['Emission Color'])
            bsdf.inputs['Emission Strength'].default_value = 1.0
            target(r)
            bpy.ops.object.bake(type='EMIT')
        for l in list(bsdf.inputs['Emission Color'].links):
            bt.links.remove(l)
        bsdf.inputs['Emission Strength'].default_value = 0.0
        if 'normal' in newimg:
            target('normal')
            bk.normal_space = 'TANGENT'
            bpy.ops.object.bake(type='NORMAL')
        import tempfile
        tmpd = tempfile.mkdtemp()
        for r in ('color', 'orm'):
            if r in newimg:
                i = newimg[r]
                i.file_format = 'JPEG'
                i.filepath_raw = os.path.join(tmpd, i.name + '.jpg')
                i.save(filepath=i.filepath_raw, quality=90)
                i.source = 'FILE'
                i.reload()
        for i in newimg.values():
            i.pack()
        bpy.data.objects.remove(bsrc)
        bpy.data.materials.remove(bmat)
        log('baked', sorted(newimg))
    else:
        mat = bpy.data.materials.new(MAT)
        me.materials.append(mat)


def frontback_uvs(ob, log=print, smooth=30, small=0.02, method=None):
    """UVs in two pieces for painting: the front (facing +x) and the back, cut down the sides (over the crown, along the
    inner legs, round each limb's side), each unwrapped (angle based) and then turned and scaled to how it looks from
    the front or the back, upright, metres to metres: the front on the left of the image, the back on the right.
    smooth: passes smoothing which way the skin faces before it is split, so the seam runs clean; small: a patch of one
    side under this share of the faces is given to the side round it."""
    me = ob.data
    M = ob.matrix_world
    R3 = M.to_3x3()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    nx = np.array([(R3 @ v.normal).normalized().x for v in bm.verts])
    nbr = [np.array([e.other_vert(v).index for e in v.link_edges]) for v in bm.verts]
    for _ in range(smooth):
        nx = 0.5 * nx + 0.5 * np.array([nx[n].mean() if len(n) else nx[i] for i, n in enumerate(nbr)])
    lab = np.array([1 if nx[[v.index for v in f.verts]].mean() >= 0 else 0 for f in bm.faces])
    fn = [[g.index for e in f.edges for g in e.link_faces if g is not f] for f in bm.faces]
    def comps():
        seen = np.full(len(lab), -1)
        cs = []
        for f0 in range(len(lab)):
            if seen[f0] >= 0:
                continue
            st, c = [f0], []
            seen[f0] = len(cs)
            while st:
                f = st.pop()
                c.append(f)
                for g in fn[f]:
                    if seen[g] < 0 and lab[g] == lab[f0]:
                        seen[g] = len(cs)
                        st.append(g)
            cs.append(c)
        return cs
    for _ in range(10):  # (small patches handed to the side round them, until two sides remain or nothing changes)
        cs = comps()
        flip = [c for c in cs if len(c) < small * len(lab)]
        if not flip:
            break
        for c in flip:
            lab[c] = 1 - lab[c[0]]
    cs = comps()
    for e in bm.edges:
        lf = e.link_faces
        e.seam = bool(len(lf) == 2 and lab[lf[0].index] != lab[lf[1].index])
    bm.to_mesh(me)
    bm.free()
    log('front/back:', len(cs), 'pieces', sorted((len(c) for c in cs), reverse=True)[:6], 'faces')
    # (unwrapped along the seams)
    for o in bpy.context.scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    if not me.uv_layers:
        me.uv_layers.new(name='UVMap')
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    METHOD = method or os.environ.get('LAYERFORM_FB_METHOD', 'PROJECT')
    if METHOD == 'PROJECT':
        # (each loop's UV its vertex as seen from the front (y, z) or the back (-y, z); relaxed below)
        bpy.ops.object.mode_set(mode='OBJECT')
        uvl0 = me.uv_layers.active.data
        Wv = [M @ v.co for v in me.vertices]
        for c in cs:
            fr_ = lab[c[0]] == 1
            for f in c:
                for li in me.polygons[f].loop_indices:
                    p_ = Wv[me.loops[li].vertex_index]
                    uvl0[li].uv = (p_.y if fr_ else -p_.y, p_.z)
        RELAX_IT = int(os.environ.get('LAYERFORM_FB_RELAX', '200'))
        if RELAX_IT:
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.uv.select_all(action='SELECT')
            bpy.ops.uv.minimize_stretch(iterations=RELAX_IT)
            bpy.ops.object.mode_set(mode='OBJECT')
    else:
        bpy.ops.uv.unwrap(method=METHOD, margin=0.0)
        bpy.ops.object.mode_set(mode='OBJECT')
    # (spots the front or back view cannot lay flat - a hand seen edge-on - cut out as their own islands: the flipped
    # faces, grown a few rings within their piece, unwrapped by minimum stretch (no flips), set in a row under the two views at true size)
    uvl = me.uv_layers.active.data
    def area2(f):
        P = np.array([uvl[li].uv[:] for li in me.polygons[f].loop_indices])
        return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    patches = []
    if METHOD == 'PROJECT':
        flipped = {f for f in range(len(lab)) if area2(f) <= 0}
        grow = set(flipped)
        for _ in range(3):
            grow |= {g for f in grow for g in fn[f] if lab[g] == lab[f]}
        seen = set()
        for f0 in sorted(grow):
            if f0 in seen:
                continue
            st, c = [f0], []
            seen.add(f0)
            while st:
                f = st.pop()
                c.append(f)
                for g in fn[f]:
                    if g in grow and g not in seen and lab[g] == lab[f0]:
                        seen.add(g)
                        st.append(g)
            patches.append(c)
        inpatch = {f: k for k, c in enumerate(patches) for f in c}
        if patches:
            bm = bmesh.new()
            bm.from_mesh(me)
            for e in bm.edges:
                lf = e.link_faces
                if len(lf) == 2 and inpatch.get(lf[0].index, -1) != inpatch.get(lf[1].index, -1):
                    e.seam = True
            bm.to_mesh(me)
            bm.free()
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_mode(type='FACE')
            bpy.ops.mesh.select_all(action='DESELECT')
            be = bmesh.from_edit_mesh(me)
            be.faces.ensure_lookup_table()
            for f in inpatch:
                be.faces[f].select_set(True)
            be.select_flush_mode()
            bmesh.update_edit_mesh(me)
            bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', margin=0.0)  # (angle based folded 53 of the hands' 538 faces)
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.object.mode_set(mode='OBJECT')
            uvl = me.uv_layers.active.data
        cs = [[f for f in c if f not in inpatch] for c in cs]
        log('front/back:', len(flipped), 'faces the views fold;', len(patches), 'spots cut out as their own islands',
            sorted((len(c) for c in patches), reverse=True)[:8])
    # (each piece turned, scaled and moved onto its view: front (y, z), back (-y, z), seen upright; a spot turned to its
    # view and scaled to its true size)
    W = np.array([(M @ v.co)[:] for v in me.vertices])
    pieces = []
    for kind, c in [('view', c) for c in cs if c] + [('spot', c) for c in patches]:
        loops = [li for f in c for li in me.polygons[f].loop_indices]
        U = np.array([uvl[li].uv[:] for li in loops])
        P = W[[me.loops[li].vertex_index for li in loops]]
        front = bool(lab[c[0]] == 1)
        Q = np.stack([P[:, 1] if front else -P[:, 1], P[:, 2]], 1)
        mu, mq = U.mean(0), Q.mean(0)
        A, B = U - mu, Q - mq
        u_, sv, vt = np.linalg.svd(A.T @ B)
        D = np.diag([1, np.sign(np.linalg.det(vt.T @ u_.T))])
        Rr = vt.T @ D @ u_.T
        if kind == 'view':
            sc = (sv * np.diag(D)).sum() / (A ** 2).sum()
        else:
            a3 = sum(me.polygons[f].area for f in c) * (M.to_scale()[0] ** 2)
            a2 = abs(sum(area2(f) for f in c))
            sc = math.sqrt(a3 / a2) if a2 > 0 else 1.0
        X = (sc * (Rr @ A.T)).T + (mq if kind == 'view' else 0)
        pieces.append([kind, front, loops, X])
    gap = 0.03
    fr = [p for p in pieces if p[0] == 'view' and p[1]]
    bk = [p for p in pieces if p[0] == 'view' and not p[1]]
    sp = [p for p in pieces if p[0] == 'spot']
    def box(ps):
        X = np.concatenate([p[3] for p in ps])
        return X.min(0), X.max(0)
    (f0, f1), (b0, b1) = box(fr), box(bk)
    z0 = min(f0[1], b0[1])
    for p in fr:
        p[3] = p[3] - [f0[0], z0]
    for p in bk:
        p[3] = p[3] - [b0[0] - (f1[0] - f0[0]) - gap, z0]
    x = 0.0
    for p in sorted(sp, key=lambda p: -(p[3][:, 1].max() - p[3][:, 1].min())):
        lo, hi = p[3].min(0), p[3].max(0)
        p[3] = p[3] - lo + [x, -gap - (hi[1] - lo[1])]
        x += hi[0] - lo[0] + gap
    X = np.concatenate([p[3] for p in pieces])
    lo = X.min(0)
    span = (X.max(0) - lo).max()
    m = 0.01
    for p in pieces:
        for li, xy in zip(p[2], (p[3] - lo) / span * (1 - 2 * m) + m):
            uvl[li].uv = xy
    log('front/back UVs: front', round(float(f1[0] - f0[0]), 3), 'm wide, back', round(float(b1[0] - b0[0]), 3),
        'm;', len(sp), 'spots; image spans', round(float(span), 3), 'm')


def relayout(obj, bake_from=None, mat=None, uv='frontback', res=2048, log=print):
    """New UVs on an existing mesh (uv='frontback') and its maps baked again from bake_from (default: the object's own
    current material, by a copy of it kept as the bake source). Returns the object."""
    ob = obj if not isinstance(obj, str) else bpy.data.objects[obj]
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    tmp = None
    if bake_from:
        bfrom = bake_from if not isinstance(bake_from, str) else bpy.data.objects[bake_from]
    else:
        # (the object as it is now, paint and all, kept aside as the source)
        bfrom = tmp = ob.copy()
        tmp.data = ob.data.copy()
        bpy.context.scene.collection.objects.link(tmp)
        for i, m_ in enumerate(ob.data.materials):
            tmp.data.materials[i] = m_.copy() if m_ else None
    MATN = mat or (ob.name + '-mat')
    for m_ in bfrom.data.materials:  # (the source's images kept clear of the names the new ones take)
        for n_ in (m_.node_tree.nodes if m_ and m_.use_nodes else []):
            if n_.type == 'TEX_IMAGE' and n_.image and n_.image.name.startswith(MATN + '_'):
                n_.image.name = n_.image.name + '-was'
    if uv == 'frontback':
        frontback_uvs(ob, log)
    hidden = (bfrom.hide_get(), bfrom.hide_viewport, bfrom.hide_render)
    bfrom.hide_set(False)
    bfrom.hide_viewport = bfrom.hide_render = False
    try:
        bake_maps(ob, bfrom, MATN, 1, bool(bake_from), res, log)
    finally:
        if tmp:
            me_ = tmp.data
            mats = [m_ for m_ in me_.materials if m_]
            bpy.data.objects.remove(tmp)
            bpy.data.meshes.remove(me_)
            for m_ in mats:
                if m_.users == 0:
                    bpy.data.materials.remove(m_)
        else:
            bfrom.hide_set(hidden[0])
            bfrom.hide_viewport, bfrom.hide_render = hidden[1], hidden[2]
    return ob
