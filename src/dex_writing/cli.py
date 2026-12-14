"""Turn a local handwriting video into a synchronized MuJoCo replay."""

import argparse
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from . import ReplayError

RENDERERS = {"quick": "MuJoCo Quick", "studio": "Blender Studio"}


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {"demo", "verify"}:
        from .__main__ import main as legacy

        return legacy()

    parser = argparse.ArgumentParser(prog="dex-writing", description=__doc__)
    parser.add_argument("video", type=Path, help="Path to a handwriting recording")
    parser.add_argument(
        "--mode",
        choices=("auto", "ink", "motion"),
        default="auto",
        help="Follow visible ink or estimate the path from pen motion (default: auto)",
    )
    parser.add_argument(
        "--renderer",
        choices=("auto", *RENDERERS),
        default="auto",
        help="Use Blender Studio or MuJoCo Quick. Auto prefers Studio when installed.",
    )
    parser.add_argument(
        "--lettering",
        action="store_true",
        help="Use the film's edited curves for examples/feel-good.mov only.",
    )
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    if not video.is_file():
        parser.error(f"File not found: {video}")

    from .replay import replay

    root = Path("runs")
    root.mkdir(exist_ok=True)
    prefix = datetime.now().strftime("%Y%m%d-%H%M%S-")
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    print(folder.resolve(), flush=True)
    try:
        result = replay(
            video,
            folder,
            mode=args.mode,
            renderer=args.renderer,
            lettering=args.lettering,
            progress=lambda message: print(message, flush=True),
        )
    except ReplayError as exc:
        parser.exit(1, f"{exc}\n")
    print(result["message"], "·", RENDERERS[result["renderer"]])
    print(folder / result["video"])


if __name__ == "__main__":
    main()
