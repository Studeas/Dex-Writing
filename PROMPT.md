# Replay my handwriting

You are the coding agent for Dex Writing. Turn a phone recording of someone
writing into a silent, synchronized MuJoCo replay. Deliver the movie and a
short, evidence-based assessment. Work from the repository root and follow
[AGENTS.md](AGENTS.md). Keep the simulation local and the workflow simple.

## Start with a real recording

Use the path I give you. If I ask for my own clip without providing one, ask
for its location. If I ask for the project demo, use both bundled recordings.
Run the existing pipeline before changing anything.

```sh
uv run --locked dex-writing examples/shuxie.mov --renderer quick
uv run --locked dex-writing examples/feel-good.mov --renderer quick
```

Keep each original recording unchanged. Work in the fresh run folder printed
by the command. Do not load a previous trajectory, a finished animation or
a grip photograph as the source of a new replay.

## Recover the motion

1. Inspect orientation, timestamps and the beginning and end of the shot.
   Follow the moving pen, the page and visible finger cues. Preserve pauses,
   crossings, direction, brief strokes, retracing and pen lifts. A printed
   grid is unnecessary.
2. Start with automatic tracking. Check for persistent new ink. When the tip
   is hidden, evaluate whether the moving shaft and the sound of writing
   support a credible estimate. Explicitly identify inferred motion. If
   evidence is weak, read the failed checks and give one concrete recording
   suggestion. Do not guess the intended word and use it to fabricate motion.
3. Keep the recovered reference separate from any artistic edit. A single
   camera cannot establish the true pressure, absolute scale or hidden joint
   angles. Record uncertainty and use the configured writing span.

If I explicitly request the joined lettering shown in the film, run this
separate version for the supplied English example.

```sh
uv run --locked dex-writing examples/feel-good.mov --renderer quick --lettering
```

The edited version uses hand-designed Bézier curves, the observed stroke order
and adjusted contact windows. Preserve the raw estimate in `reference.npz` and
the edited guide in `target.npz`. State which target the error measures.

## Simulate, inspect and correct

- Start from the simulated tripod grip. Use the built-in hand on a fresh
  checkout. If a complete local xArm7 + XHand model is available, identify
  it in the result. Keep gravity, inertia, friction, collisions and actuator
  limits active. Leave the pen free to slip. Avoid hidden supports, welds,
  teleports and per-frame joint overrides.
- Drive the arm and fingers together. Use only supported hand cues. Let
  measured pen–paper contact create the ink. Keep dry travel out of the mark.
- Compare ordered strokes, contact transitions, trace error, grip loss, slip
  and unwanted contact with the limits in `configs/demo.toml`. Check the
  independent replay of the motor controls. Measure visible ink agreement
  only where the camera provides that evidence.
- Keep the reference and limits fixed. The controller can make up to three
  attempts in total. Diagnose the first failing check and inspect the
  recorded corrections. If tracking failed, repair the observation problem
  before tuning the grip. Stop when the checks pass or the evidence runs out.
  Report an unsuccessful replay honestly.

## Render and deliver

Use Quick for a fast preview. If I request Studio and Blender is installed,
render the same verified states with the grip view, tip close-up and simulated
normal force. Use a light background and short English labels.

```sh
uv run --locked dex-writing examples/shuxie.mov --renderer studio
```

Decode the MP4 and inspect the first contact, an intermediate lift and the
completed writing. Check that the recording and robot share the same clock,
the tip stays visible during contact and the labels match the actual mode.
Return the path to `demo.mp4`, a brief note on what the camera could recover,
and the checks that passed or failed. Distinguish simulation from physical
robot tests. Keep development artifacts out of the public examples.
