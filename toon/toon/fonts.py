"""One place that finds the font files the films use, on macOS, on Windows seen from WSL2, and on Linux.

    from toon.fonts import font
    path, index = font("rounded_bold")          # -> ("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", 0)
    ImageFont.truetype(path, size, index=index)

Logical fonts (the Mac file each one was designed with):

    rounded_bold          Arial Rounded MT Bold      captions, contact-sheet labels, prop type
    slab, slab_bold       Rockwell                   prop type
    typewriter, typewriter_bold, typewriter_cond_bold   American Typewriter
    geometric_bold, geometric_xcond                     Futura Bold / Futura Condensed ExtraBold
    didone_bold           Bodoni 72 Bold
    plain_bold            Arial Bold (Helvetica)     proof-sheet labels

Search order for each logical font (the first file that exists wins):
    1. $TOON_FONT_DIR, then 2. video-system/fonts/  -- a file named <logical name>.ttf/.otf/.ttc, or the Mac or
       Windows file name listed below (case-insensitive). A .ttc dropped in uses the same face index as on the Mac.
    3. the macOS system files (the look the films were made with)
    4. Windows fonts seen from WSL2: $TOON_WINDOWS_FONTS if set, then /mnt/c/Windows/Fonts
    5. open-licence Linux fonts (known /usr/share/fonts paths, then fc-match), last a DejaVu face.

`report()` lists what every logical font resolved to (tools/check_setup.py prints it).
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]           # video-system/
REPO_FONTS = ROOT / "fonts"
MAC = "/System/Library/Fonts/Supplemental/"
WIN_DIRS = ("/mnt/c/Windows/Fonts",)

# logical name -> (description, [(mac file, index)], [windows file names], [(linux family for fc-match, style, known paths)])
_DV = "/usr/share/fonts/truetype/dejavu/"
FONTS: dict[str, tuple] = {
    "rounded_bold": (
        "Arial Rounded MT Bold (captions)",
        [(MAC + "Arial Rounded Bold.ttf", 0)],
        ["ARLRDBD.TTF"],
        [("M PLUS 1", "ExtraBold", ["/usr/share/fonts/opentype/mplus/Mplus1-ExtraBold.otf"]),      # fonts-mplus
         ("Quicksand", "Bold", ["/usr/share/fonts/truetype/quicksand/Quicksand-Bold.ttf"]),
         ("Comfortaa", "Bold", ["/usr/share/fonts/truetype/comfortaa/Comfortaa-Bold.ttf"]),
         ("DejaVu Sans", "Bold", [_DV + "DejaVuSans-Bold.ttf"])]),
    "slab": (
        "Rockwell",
        [(MAC + "Rockwell.ttc", 0)],
        ["ROCK.TTF"],
        [("Roboto Slab", "Regular", ["/usr/share/fonts/opentype/roboto/slab/RobotoSlab-Regular.otf"]),
         ("DejaVu Serif", "Book", [_DV + "DejaVuSerif.ttf"])]),
    "slab_bold": (
        "Rockwell Bold",
        [(MAC + "Rockwell.ttc", 2)],
        ["ROCKB.TTF"],
        [("Roboto Slab", "Bold", ["/usr/share/fonts/opentype/roboto/slab/RobotoSlab-Bold.otf"]),
         ("DejaVu Serif", "Bold", [_DV + "DejaVuSerif-Bold.ttf"])]),
    "typewriter": (
        "American Typewriter",
        [(MAC + "AmericanTypewriter.ttc", 0)],
        [],
        [("Courier Prime", "Regular", ["/usr/share/fonts/opentype/courier-prime/Courier Prime.otf"]),
         ("Liberation Mono", "Regular", ["/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"]),
         ("DejaVu Sans Mono", "Book", [_DV + "DejaVuSansMono.ttf"])]),
    "typewriter_bold": (
        "American Typewriter Bold",
        [(MAC + "AmericanTypewriter.ttc", 2)],
        [],
        [("Courier Prime", "Bold", ["/usr/share/fonts/opentype/courier-prime/Courier Prime Bold.otf"]),
         ("Liberation Mono", "Bold", ["/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"]),
         ("DejaVu Sans Mono", "Bold", [_DV + "DejaVuSansMono-Bold.ttf"])]),
    "typewriter_cond_bold": (
        "American Typewriter Condensed Bold",
        [(MAC + "AmericanTypewriter.ttc", 5)],
        [],
        [("Courier Prime", "Bold", ["/usr/share/fonts/opentype/courier-prime/Courier Prime Bold.otf"]),
         ("Liberation Mono", "Bold", ["/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"]),
         ("DejaVu Sans Mono", "Bold", [_DV + "DejaVuSansMono-Bold.ttf"])]),
    "geometric_bold": (
        "Futura Bold",
        [(MAC + "Futura.ttc", 2)],
        ["GOTHICB.TTF"],                                   # Century Gothic Bold
        [("League Spartan", "Bold", ["/usr/share/fonts/opentype/league-spartan/LeagueSpartan-Bold.otf"]),
         ("URW Gothic", "Demi", ["/usr/share/fonts/opentype/urw-base35/URWGothic-Demi.otf"]),
         ("DejaVu Sans", "Bold", [_DV + "DejaVuSans-Bold.ttf"])]),
    "geometric_xcond": (
        "Futura Condensed ExtraBold",
        [(MAC + "Futura.ttc", 4)],
        ["TCCEB.TTF"],                                     # Tw Cen MT Condensed Extra Bold
        [("Nimbus Sans Narrow", "Bold", ["/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf"]),
         ("DejaVu Sans Condensed", "Bold", [_DV + "DejaVuSansCondensed-Bold.ttf"])]),
    "didone_bold": (
        "Bodoni 72 Bold",
        [(MAC + "Bodoni 72.ttc", 2)],
        ["BOD_B.TTF"],                                     # Bodoni MT Bold
        [("GFS Didot", "Bold", ["/usr/share/fonts/opentype/didot/GFSDidotBold.otf"]),
         ("C059", "Bold", ["/usr/share/fonts/opentype/urw-base35/C059-Bold.otf"]),
         ("DejaVu Serif", "Bold", [_DV + "DejaVuSerif-Bold.ttf"])]),
    "plain_bold": (
        "Arial Bold",
        [(MAC + "Arial Bold.ttf", 0), ("/System/Library/Fonts/Helvetica.ttc", 0)],
        ["arialbd.ttf"],
        [("Liberation Sans", "Bold", ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]),
         ("DejaVu Sans", "Bold", [_DV + "DejaVuSans-Bold.ttf"])]),
}


class FontNotFound(RuntimeError):
    pass


def _dir_index(d: Path) -> dict[str, Path]:
    try:
        return {p.name.lower(): p for p in d.iterdir() if p.is_file()}
    except OSError:
        return {}


def _drop_dirs() -> list[Path]:
    dirs = []
    if os.environ.get("TOON_FONT_DIR"):
        dirs.append(Path(os.environ["TOON_FONT_DIR"]).expanduser())
    dirs.append(REPO_FONTS)
    return dirs


def _win_dirs() -> list[Path]:
    ds = [os.environ["TOON_WINDOWS_FONTS"]] if os.environ.get("TOON_WINDOWS_FONTS") else []
    return [Path(d) for d in ds + list(WIN_DIRS)]


def _fc_match(family: str, style: str) -> tuple[str, int] | None:
    """fc-match always answers with something: accept it only if the family really is the one asked for."""
    if not shutil.which("fc-match"):
        return None
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}|%{index}|%{family}", f"{family}:style={style}"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if out.count("|") < 2:
        return None
    file, idx, fam = out.split("|", 2)
    if family.lower() not in fam.lower() or not Path(file).is_file():
        return None
    return file, int(idx or 0)


def _candidates(key: str):
    """(source tag, path, index) in search order, existence not yet checked (fc-match results are)."""
    _desc, mac, win, linux = FONTS[key]
    names = [f"{key}{ext}" for ext in (".ttf", ".otf", ".ttc")]
    names += [Path(p).name for p, _ in mac] + list(win)
    for d in _drop_dirs():
        idx = _dir_index(d)
        for n in names:
            p = idx.get(n.lower())
            if p is not None:
                mac_i = next((i for mp, i in mac if Path(mp).name.lower() == n.lower()), 0)
                yield f"drop-in {d}", str(p), mac_i
    for p, i in mac:
        yield "macOS", p, i
    for d in _win_dirs():
        idx = _dir_index(d)
        for n in win:
            p = idx.get(n.lower())
            if p is not None:
                yield "Windows", str(p), 0
    for fam, style, paths in linux:
        for p in paths:
            yield f"Linux ({fam} {style})", p, 0
        hit = _fc_match(fam, style)
        if hit:
            yield f"Linux fc-match ({fam} {style})", hit[0], hit[1]


@functools.lru_cache(maxsize=None)
def resolve(key: str) -> tuple[str, int, str]:
    """(path, face index, where it came from) for a logical font; raises FontNotFound with the fix."""
    if key not in FONTS:
        raise KeyError(f"unknown logical font {key!r}; known: {', '.join(FONTS)}")
    for src, p, i in _candidates(key):
        if Path(p).is_file():
            return p, i, src
    desc, mac, win, _ = FONTS[key]
    want = ", ".join([Path(p).name for p, _ in mac] + list(win)) or f"{key}.ttf"
    raise FontNotFound(
        f"font '{key}' ({desc}) not found. Copy a font file into {REPO_FONTS}/ (or a folder named by $TOON_FONT_DIR), "
        f"named {key}.ttf or one of: {want}. On Ubuntu, `sudo apt install fonts-dejavu-core fontconfig` gives a "
        f"fallback face.")


def font(key: str) -> tuple[str, int]:
    """(path, face index) of a logical font (see the module docstring)."""
    p, i, _ = resolve(key)
    return p, i


def truetype(key: str, size: int):
    """PIL ImageFont for a logical font."""
    from PIL import ImageFont
    p, i = font(key)
    return ImageFont.truetype(p, size, index=i)


def report() -> list[tuple[str, str, str]]:
    """[(logical name, 'path#index' or the error, source)] for every logical font."""
    out = []
    for k in FONTS:
        try:
            p, i, src = resolve(k)
            out.append((k, f"{p}#{i}", src))
        except FontNotFound as e:
            out.append((k, f"MISSING: {e}", ""))
    return out


if __name__ == "__main__":
    for k, p, src in report():
        print(f"{k:22s} {p}   [{src}]")
