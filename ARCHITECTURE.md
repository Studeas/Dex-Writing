# From video to simulated ink

The coding agent follows [PROMPT.md](PROMPT.md). The CLI runs the tracking,
control and verification loop locally. It makes no model API calls.

## Tracking

`cli.py` creates a fresh directory under `runs/`. `replay.py` checks the video
and selects the tracker. FFmpeg decodes upright frames at their recorded
presentation timestamps. The writing plane uses a 38 mm span.

- **Visible ink.** The tracker aligns the paper and follows the growing marks,
  tip and visible grip. It does not need the printed dots in the Chinese clip.
- **Motion estimate.** A visible tip can be followed directly. The cropped
  Feel Good clip instead uses the pen’s colored markings, shaft direction,
  notebook corner and scratching sound. That method is sensitive to the
  recording angle and pen design. Hidden pressure and strokes remain uncertain.

`reference.npz` stores the recovered path. For the English example only,
`--lettering` applies the film’s hand-drawn curves in the detected stroke order,
slightly extends some strokes into nearby lift windows and saves a separate
`target.npz`. It leaves the recording and recovered reference intact.

## Physics and checks

The included model has a seven-axis arm and twelve finger joints. It uses
simple shapes for grip contacts. The film used separate xArm7 and XHand
meshes. A complete matching local pack under `assets/` or
`../Assets_URDF2MJCF/` is detected automatically. The public examples work
without that pack.

MuJoCo steps at 0.5 ms. The hand controls a free pen through frictional
contact. The controller can adjust the grip or tracking parameters over three
attempts. Only measured nib contacts at or above 0.01 N deposit ink.

`metrics.json` records the rig, mode, attempted corrections, stroke matching,
trajectory error and grip checks. In motion mode, agreement with visible ink
is unavailable. With edited lettering, error is measured against the edited
target. Motor controls are replayed independently to check the recorded state
and forces before rendering.

## Rendering

Quick uses MuJoCo and OpenGL for a silent preview. Studio adds two Blender
Cycles views and a simulated force plot. With Blender 5.0.1 installed, try
the following command from the repository root.

```sh
uv run --locked dex-writing examples/shuxie.mov --renderer studio
```

Both renderers use source timestamps and a 30 fps display clock. Studio checks
pen-tip positions and ink counts. Its cache checks the worker, geometry, poses
and rendered image hashes. A missing or changed image invalidates the cache.
Automatic rendering prefers Studio when Blender is available. The separate
[showcase film](examples/demo.mp4) includes editing and music.
