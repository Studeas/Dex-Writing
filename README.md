# Dex Writing

[简体中文](README.zh-CN.md) · [Watch the 42-second demo](https://raw.githubusercontent.com/Studeas/Dex-Writing/main/examples/demo.mp4)

Can a robot copy your handwriting when the ink is out of view? Give it a phone video and watch a simulated hand write with a free pen in MuJoCo.

[![Two views of the robot finishing Feel Good, with the pen tip and contact force below](examples/preview.jpg)](https://raw.githubusercontent.com/Studeas/Dex-Writing/main/examples/demo.mp4)

## Try it

Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html) with `ffprobe` and `libx264`. Quick preview needs OpenGL. From the repository root, run either example.

| Recording | Command |
| --- | --- |
| [书写 · visible ink](examples/shuxie.mov) | `uv run --locked dex-writing examples/shuxie.mov --renderer quick` |
| [Feel Good · hidden tip](examples/feel-good.mov) | `uv run --locked dex-writing examples/feel-good.mov --renderer quick` |

The terminal prints the path to `runs/…/demo.mp4`. Try your own clip by replacing the path. Keep the camera steady, the tip in frame and the finished writing visible.

**Try the film’s lettering.** Add `--lettering` to the Feel Good command. This uses the clip’s timing with hand-designed curves. The default estimates the path from pen motion and sound.

Built with Astra 6.3. The CLI runs locally with a generic hand and needs no API key. The film uses separate xArm7 + XHand models. [Blender Studio](ARCHITECTURE.md#rendering) is optional.

[Full agent prompt](PROMPT.md) · [Agent guide](AGENTS.md) · [How it works](ARCHITECTURE.md) · [MIT](LICENSE) · [Media](examples/README.md)
