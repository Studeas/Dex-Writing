"""Exercise the local video command without starting a render."""

import sys
from pathlib import Path

import pytest

from dex_writing import ReplayError, cli, replay


def test_no_arguments_shows_usage(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dex-writing"])
    cli.main()
    help_text = capsys.readouterr().out
    assert "video" in help_text and "--renderer" in help_text
    assert not (tmp_path / "runs").exists()


def test_missing_file(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dex-writing", "missing.mov"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "File not found" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("requested", [None, "auto", "studio", "quick"])
def test_direct_file(monkeypatch, tmp_path, capsys, requested):
    monkeypatch.chdir(tmp_path)
    video = Path("书写 example.MOV")
    video.write_bytes(b"clip")
    args = ["dex-writing", str(video), "--mode", "ink"]
    if requested:
        args.extend(["--renderer", requested])
    monkeypatch.setattr(sys, "argv", args)
    actual = "quick" if requested == "quick" else "studio"

    def process(source, folder, mode, progress, renderer, lettering):
        assert not lettering
        assert source == video.resolve() and mode == "ink"
        assert renderer == (requested or "auto")
        progress("Tracking")
        (folder / "demo.mp4").write_bytes(b"demo")
        return {"video": "demo.mp4", "message": "Done", "renderer": actual}

    monkeypatch.setattr(replay, "replay", process)
    cli.main()
    folder, stage, message, movie = capsys.readouterr().out.splitlines()
    assert (stage, message) == ("Tracking", "Done · " + cli.RENDERERS[actual])
    assert Path(movie).is_file() and Path(movie).parent == Path(folder)
    assert video.read_bytes() == b"clip"


def test_tracking_failure_prints_guidance(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    Path("clip.mov").touch()
    monkeypatch.setattr(sys, "argv", ["dex-writing", "clip.mov"])

    def fail(source, folder, mode, renderer, progress, lettering):
        assert mode == renderer == "auto"
        raise ReplayError("Widen the shot.")

    monkeypatch.setattr(replay, "replay", fail)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert capsys.readouterr().err == "Widen the shot.\n"


def test_lettering_never_substitutes_the_demo_for_a_user_clip(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    Path("feel-good.mov").write_bytes(b"new recording")
    monkeypatch.setattr(sys, "argv", ["dex-writing", "feel-good.mov", "--lettering"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "only with examples/feel-good.mov" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.npz"))
