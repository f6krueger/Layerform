# Layerform

Layered retopology for Blender. Give it any mesh and it rebuilds it as rings: the model is cut into its parts, each
part is ringed in layers, the layers are joined in quads, and the source's painted maps are baked across.

## How it works

1. **Parts.** Horizontal probe cuts every 2 mm follow each outline down the model until it splits, merges or ends.
   Each run is a part: on a body, the head–neck–trunk, each arm, hand, finger and leg.
2. **Layers.** Each part picks its own layers. Level 0 is the measurement layers: its ends and its widest and
   narrowest points. Levels 1, 2, 3… fill in only where the shape between two layers departs from a straight blend
   (by over 4, 2, 1 mm). Every vertex is tagged with its level (vertex groups `level_0`…, attribute `level`), so you
   can select a level's rings. *Even* mode instead puts a layer every *Spacing*.
3. **Rings.** Each layer's outline gets evenly spaced vertices (*Edge length*), lined up with the ring above so the
   columns run straight. Limbs, hands and fingers are cut square to their own middle line; the trunk and head stay level.
4. **Joins.** Where a part splits (crotch, armpits, finger webs), the parent's ring is shared out among the children and
   the gaps are closed by chords settled onto the skin. Ends finish in a quad dome.
5. **Finish.** The left half is mirrored onto the right when the model is symmetric. A flattening pass makes the quads
   flat while sliding along the source's surface, and quads still bent past 5° are split in two. UVs are one strip per
   part, with seams down its back. The source's colour, ORM and normal maps are baked onto them.

*Make symmetric* (`sym=1`) centres the source across Y = 0 and mirrors its left half onto its right before anything is
cut, smoothing a 10 mm band down the middle so the halves meet without a crease. *Bake from* (`bake_from=<object>`) bakes the maps from another mesh, such as the high-poly original of a low, with
its normal map taken from that mesh's own surface when it has none.
*Quick* (`proxy=<n>`) cuts a dense source, such as a 270k-vertex scan, from a copy decimated to about *n* vertices and
bakes from the full one: on a 272k-vertex body, 8 minutes against over an hour. The cuts walk every edge of the source,
so their time grows with its density; the rings are spaced by *Edge length*, not by the source, so little is lost.

*UVs: Front/back (for painting)* (`uv=frontback`) cuts the model down its sides into a front and a back and lays each out
as that view of the model, upright, side by side, so the texture reads like a character sheet. Spots the views can't lay
flat (a hand seen edge-on) are cut out as small islands in a row underneath, at true size. **Relayout front/back** does
the same to an existing mesh and bakes its maps again (from *Bake from*, or from its own paint); from the command line,
`obj=<object> uv=frontback [bake_from=<high>]`.

## The add-on

Install `dist/layerform-<version>.zip` (Edit > Preferences > Get Extensions > Install from Disk), or from a terminal:

    blender --command extension build --source-dir layerform --output-dir dist
    blender --command extension install-file -r user_default -e dist/layerform-0.1.4.zip

Select a mesh in Object Mode, open the sidebar (N) > **Layerform**, and press **Build**. The result is a new object
named `<source>_layerform`. A body of ~1,200 vertices takes about a minute, mostly the flattening pass and the bake.

## The command line

    blender -b model.blend -P cli/layerform_cli.py -- src=<object> out=<new object> preset=recommended save=out.blend

Options: `h` `e` `levels` `maxlevel` `axis` `qcaps` `vary` `vary_step` `uv` `flat` `bake` `sym` `bake_from` `proxy`, and the experimental `parts` `quads` `corners`
`smooth` `relax` `lockz` (see the notes at the top of `layerform/core.py`). `preset=recommended` is
`levels=3 e=0.02 axis=1 qcaps=1 uv=tubes vary=1 vary_step=0.25`. `glb=out.glb` exports the result.

Check a result against its source:

    blender -b out.blend --python-exit-code 1 -P tools/check.py -- <result> <source>

## Where it came from

Built in the Ironstriders project (2026-12-05) to rebuild its base woman. The steps that were tried and measured worse
(smoothing the source, an end smoothing pass, quad joins, snapping to facet corners) are kept as off-by-default
switches, with the numbers, in the notes at the top of `layerform/core.py`.

## Licence

GPL-3.0-or-later (Blender add-ons that use its Python API are GPL).
