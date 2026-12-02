import shutil
from pathlib import Path

import pytest

from presup_maptask.maps import gs_command, render_all

needs_gs = pytest.mark.skipif(shutil.which("gs") is None, reason="Ghostscript not installed")

TINY_PS = "%!PS\nnewpath 10 10 moveto 100 100 lineto stroke\nshowpage\n"


def test_gs_command_is_sandboxed() -> None:
    cmd = gs_command(Path("in.ps"), Path("out.png"), dpi=150)
    assert "-dSAFER" in cmd
    assert "-r150" in cmd
    assert cmd[-1] == "in.ps"


def test_render_all_fails_on_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        render_all(tmp_path, tmp_path / "out")


@needs_gs
def test_render_all_keeps_map_names(tmp_path: Path) -> None:
    for name in ("map0f.ps", "map0g.ps"):
        (tmp_path / name).write_text(TINY_PS)
    outputs = render_all(tmp_path, tmp_path / "png", dpi=10)
    assert [p.name for p in outputs] == ["map0f.png", "map0g.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in outputs)
