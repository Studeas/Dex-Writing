# Dex Writing

[English](README.md) · [观看 42 秒成片](https://raw.githubusercontent.com/Studeas/Dex-Writing/main/examples/demo.mp4)

看不到纸上的字迹，机械手还能跟着写吗？给它一段手机录像，看 MuJoCo 里的机械手如何握住一支笔，逐笔复现你的书写动作。

[![机械手写下 Feel Good，画面下方为笔尖特写和接触力曲线](examples/preview.jpg)](https://raw.githubusercontent.com/Studeas/Dex-Writing/main/examples/demo.mp4)

## 试一试

安装 [uv](https://docs.astral.sh/uv/) 和包含 `ffprobe`、`libx264` 的 [FFmpeg](https://ffmpeg.org/download.html)。快速预览需要 OpenGL。在仓库根目录任选一条运行。

| 录像 | 命令 |
| --- | --- |
| [书写 · 字迹可见](examples/shuxie.mov) | `uv run --locked dex-writing examples/shuxie.mov --renderer quick` |
| [Feel Good · 笔尖在画面外](examples/feel-good.mov) | `uv run --locked dex-writing examples/feel-good.mov --renderer quick` |

终端会打印 `runs/…/demo.mp4` 的路径。换成自己的视频路径就能试写。建议固定手机，让笔尖始终入镜，收笔后露出完整字迹。

**试试成片里的连写体。** 在英文示例命令末尾加 `--lettering`，就能用录像里的落笔节奏驱动手工设计的字形。默认模式根据笔杆运动和摩擦声估计轨迹。

项目借助 Astra 6.3 开发。程序在本地运行，内置通用手模型，无需 API 密钥。成片中的 xArm7 和 XHand 模型需自行提供。也可选用 [Blender 渲染](ARCHITECTURE.md#rendering)。

[完整提示词](PROMPT.md) · [Agent 指南](AGENTS.md) · [工作原理](ARCHITECTURE.md) · [MIT 许可](LICENSE) · [媒体说明](examples/README.md)
