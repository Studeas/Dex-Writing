# Dex Writing

Help someone replay a writing video in MuJoCo. Work from the repository root.
Read the [quick start](README.md), the [full agent prompt](PROMPT.md) and the
[architecture](ARCHITECTURE.md). Keep a normal replay to one local command.

## Run a clip

Use the requested recording. If the user just wants to try the project, start
with the Chinese clip. Leave each input untouched and use a new output folder.

```sh
uv run --locked dex-writing examples/shuxie.mov --renderer quick
uv run --locked dex-writing examples/feel-good.mov --renderer quick
```

Each command prints the run directory and the final MP4 path. Inspect the
decoded movie and the checks in `metrics.json`. A tracking failure can leave
`tracking.json` with a specific recording tip. Tell the user what failed.

## Where to work

| Question | Components in `src/dex_writing/` |
| --- | --- |
| Which input, tracker, renderer or retry? | `cli.py`, `replay.py`, `__main__.py` |
| What did the camera observe? | `vision.py`, `hand.py`, `exposed.py`, `inkless.py` |
| Where do the film’s custom letter shapes come from? | `lettering.py` |
| How do the hand, motors and pen interact? | `scene.py`, `compact.py`, `control.py` |
| Did the pen make the intended marks? | `evaluate.py`, `study.py` |
| How is the video drawn? | `preview.py`, `render.py`, `cinema.py`, `film.py`, `blender.py`, `studio.py`, `compact_visual.py`, `montage.py`, `transfer.py` |

## Invariants

- Keep recordings, local assets, generated runs and caches private. The two
  sanitized recordings, the film and its cover are the published exceptions.
- Preserve the source clock, stroke order, pen lifts and observation confidence.
  Keep inferred contact distinct from visible ink. Never fill gaps with a font.
- The only authored path is the explicit `--lettering` option for the bundled
  Feel Good recording. Keep the unmodified estimate and report the edited target.
- Keep the pen free, drive the motors and deposit ink only from measured
  nib–paper contact. Keep physics and acceptance limits in `configs/demo.toml`.
  Never relax a gate to force a successful export.
- Keep the built-in hand usable without external models. Label the rig actually
  used. Keep the source of pressure values clear. All forces are simulated.
- Never use the showcase movie as input, expected pixels or fallback output.
  Reuse Studio views only when the worker, geometry, poses and images match.

## Verify changes

```sh
uv run --locked ruff check .
uv run --locked pytest -q
```

Run both clips after a tracking or controller change. Run the optional lettering
example after changing its timing or shapes. Check both renderers after editing
video code. Report the actual commands, model, checks, skipped tests and any
unverified platform. Keep the two READMEs consistent and user-facing.
