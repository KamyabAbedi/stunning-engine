"""Render HCRC Map Task PostScript maps to PNG.

The HCRC maps are scanned bitmaps wrapped in PostScript. PostScript is a
programming language, so files are rendered with Ghostscript in -dSAFER mode,
which blocks file-system access from inside the document.
"""

import argparse
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

DEFAULT_DPI = 150


def gs_command(src: Path, dst: Path, dpi: int = DEFAULT_DPI) -> list[str]:
    """Build the Ghostscript command that renders one PS page to PNG."""
    return [
        "gs",
        "-q",
        "-dSAFER",
        "-dBATCH",
        "-dNOPAUSE",
        "-sDEVICE=png16m",
        f"-r{dpi}",
        f"-sOutputFile={dst}",
        str(src),
    ]


def render_map(src: Path, dst: Path, dpi: int = DEFAULT_DPI) -> Path:
    """Render one PostScript map to PNG and return the output path."""
    if shutil.which("gs") is None:
        raise RuntimeError("Ghostscript (gs) not found on PATH")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(gs_command(src, dst, dpi), check=True, capture_output=True)
    return dst


def render_all(
    src_dir: Path, dst_dir: Path, dpi: int = DEFAULT_DPI, overwrite: bool = False
) -> list[Path]:
    """Render every map*.ps in src_dir to dst_dir/<same stem>.png."""
    sources = sorted(src_dir.glob("map*.ps"))
    if not sources:
        raise FileNotFoundError(f"No map*.ps files in {src_dir}")
    outputs = []
    for src in sources:
        dst = dst_dir / f"{src.stem}.png"
        if overwrite or not dst.exists():
            render_map(src, dst, dpi)
        outputs.append(dst)
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render HCRC PostScript maps to PNG.")
    parser.add_argument("--src", type=Path, default=Path("data/raw/hcrc/fullsizemaps"))
    parser.add_argument("--dst", type=Path, default=Path("data/interim/maps"))
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    paths = render_all(args.src, args.dst, args.dpi, args.overwrite)
    print(f"Rendered {len(paths)} maps to {args.dst} at {args.dpi} dpi")
