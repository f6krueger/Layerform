# Layerform: rules for Claude

Layerform is a Blender add-on (`layerform/`) and a command-line tool (`cli/layerform_cli.py`) that run the same
`layerform.core.build()`. The owner uses the add-on; Claude uses the command line.

- **One algorithm.** Change `layerform/core.py` only. The add-on and the CLI are thin wrappers; never fork the logic.
- **Measure every change.** Before changing the algorithm, freeze a baseline run (same model, same options), then run
  `tools/check.py` on both. Keep a change only if it improves its target without making the other numbers worse. A
  change that measures worse stays as an off-by-default switch, with its numbers in the notes at the top of `core.py`.
- **Check before showing.** Nothing from Layerform is shown to the owner as a result until `tools/check.py` passes
  (no open or shared edges). Fit-check renders while working are fine. The project a model is for may have its own
  gates (Ironstriders: `art/models/src/gen/gate.py`), which also apply there: never relax a threshold to pass one.
- **Blender versions.** The add-on targets Blender 4.2+ (extension format, `blender_manifest.toml`). The owner's 5.3 is
  `D:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe`. After a change, rebuild and reinstall:
  `blender --command extension build --source-dir layerform --output-dir dist`, then
  `blender --command extension install-file -r user_default -e dist/layerform-<version>.zip`; bump the version in
  `blender_manifest.toml` and `bl_info` together.
- **The owner's files.** Layerform builds new objects; it never changes the source object. Work on copies in the
  scratchpad until a result passes, and save into the owner's .blend only when asked.
