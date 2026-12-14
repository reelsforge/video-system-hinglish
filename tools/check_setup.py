#!/usr/bin/env python3
"""Check that this machine can render the films (macOS, or Windows 11 + WSL2 Ubuntu, or plain Ubuntu 24.04).

    python3 tools/check_setup.py              # from video-system/  (stdlib only)
    cd toon && uv run python ../tools/check_setup.py
    python3 tools/check_setup.py --quick      # skip the test render

Prints one PASS / WARN / FAIL line per check, with the exact command that fixes each failure, and exits 1 if
anything FAILed. The last check renders pet-rock frame 800 and compares it with dist/ref_stills (made on the Mac):
fonts and rsvg-convert versions differ between machines, so a small difference is expected and allowed.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]        # video-system/
TOON = ROOT / "toon"
MODELS = ROOT / "audio" / "models"
REF = ROOT / "dist" / "ref_stills"
REF_FRAME = 800

# measured on the M1 Pro (see the porting report): a cold pet-rock render writes this much cache
CACHE_NEED_GB = 5.0
WORKER_GB = 1.75         # extra resident memory per render worker (forked after the prewarm)
BASE_GB = 2.5            # the parent process after the prewarm
MAX_WORKERS = 4

APT = "sudo apt update && sudo apt install -y"
# tested from zero in an ubuntu:24.04 container (aarch64), 2026-12-10
APT_ALL = (f"{APT} librsvg2-bin ffmpeg fontconfig fonts-dejavu-core fonts-liberation fonts-urw-base35 "
           "fonts-mplus fonts-roboto-slab fonts-courier-prime fonts-league-spartan fonts-gfs-didot "
           "curl ca-certificates")
# Windows files that are the same design as the Mac font (the others are near stand-ins)
SAME_DESIGN_ON_WINDOWS = {"rounded_bold", "slab", "slab_bold", "plain_bold"}

results: list[tuple[str, str]] = []


def say(status: str, what: str, fix: str = "") -> None:
    results.append((status, what))
    line = f"{status:4s}  {what}"
    if fix and status != "PASS":
        line += f"\n      fix: {fix}"
    print(line, flush=True)


def run(cmd, cwd=None, env=None, timeout=600) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return 127, str(e)


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def check_os() -> None:
    if sys.platform == "darwin":
        say("PASS", f"OS: macOS {platform.mac_ver()[0]} ({platform.machine()})")
    elif is_linux():
        try:
            rel = dict(l.split("=", 1) for l in Path("/etc/os-release").read_text().splitlines() if "=" in l)
            name = rel.get("PRETTY_NAME", "Linux").strip('"')
        except OSError:
            name = "Linux"
        where = "WSL2" if wsl() else ("container" if Path("/.dockerenv").exists() else "native")
        ok = "Ubuntu" in name
        say("PASS" if ok else "WARN", f"OS: {name} ({where}, {platform.machine()})",
            "" if ok else "tested on Ubuntu 24.04; other distributions need the same packages under their own names")
    else:
        say("FAIL", f"OS: {sys.platform} is not supported directly",
            "on Windows install WSL2 Ubuntu 24.04 (PowerShell as admin: wsl --install -d Ubuntu-24.04) and run inside it")
    rp = str(ROOT.resolve())
    if rp.startswith("/mnt/") and wsl():
        say("FAIL", f"repo is on the Windows drive ({rp}): the caches are 10x slower there",
            f"mkdir -p ~/work && cp -r '{rp}' ~/work/ && cd ~/work/{ROOT.name}")
    else:
        say("PASS", f"repo location {rp}")


def check_python_uv() -> None:
    v = sys.version_info
    say("PASS", f"python {platform.python_version()} running this check ({sys.executable})") if v >= (3, 10) else \
        say("WARN", f"python {platform.python_version()} is old (fine for this check; renders use uv's 3.12)")
    uv = shutil.which("uv")
    if not uv:
        say("FAIL", "uv not found", "curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env")
        return
    code, out = run([uv, "--version"])
    say("PASS", f"uv: {out.strip()}")
    pv = (TOON / ".python-version")
    if pv.exists():
        say("PASS", f"toon/.python-version pins python {pv.read_text().strip()}")
    venv = TOON / ".venv"
    if not venv.exists():
        say("FAIL", "toon/.venv missing (packages not installed)", f"cd '{TOON}' && uv sync --frozen")
    else:
        say("PASS", "toon/.venv present (uv sync done)")


def check_tools() -> None:
    rs = os.environ.get("RSVG_CONVERT") or shutil.which("rsvg-convert") or (
        "/opt/homebrew/bin/rsvg-convert" if Path("/opt/homebrew/bin/rsvg-convert").exists() else None)
    fix_rs = "brew install librsvg" if sys.platform == "darwin" else f"{APT} librsvg2-bin"
    if not rs:
        say("FAIL", "rsvg-convert not found", fix_rs)
    else:
        code, out = run([rs, "--version"])
        m = re.search(r"version\s+([\d.]+)", out)
        say("PASS" if code == 0 else "FAIL", f"rsvg-convert {m.group(1) if m else '?'} ({rs})", fix_rs)
    ff = shutil.which("ffmpeg")
    fix_ff = "brew install ffmpeg" if sys.platform == "darwin" else f"{APT} ffmpeg"
    if not ff:
        say("FAIL", "ffmpeg not found", fix_ff)
    else:
        code, out = run([ff, "-hide_banner", "-version"])
        ver = out.split("\n")[0].replace("ffmpeg version ", "").split(" ")[0]
        code, enc = run([ff, "-hide_banner", "-encoders"])
        has = "libx264" in enc
        say("PASS" if has else "FAIL", f"ffmpeg {ver} ({ff}), libx264 {'yes' if has else 'NO'}", fix_ff)
    if is_linux():
        say("PASS" if shutil.which("fc-match") else "WARN", "fontconfig (fc-match) for the Linux font fallbacks",
            f"{APT} fontconfig")
    if not shutil.which("bash"):
        say("FAIL", "bash missing (audio/build.sh)", f"{APT} bash")


def check_fonts() -> None:
    sys.path.insert(0, str(TOON))
    try:
        from toon import fonts as F  # stdlib-only module
    except Exception as e:  # noqa: BLE001
        say("FAIL", f"cannot load toon/toon/fonts.py ({e})", "re-extract the bundle")
        return
    for key, path, src in F.report():
        if path.startswith("MISSING"):
            say("FAIL", f"font {key}: {path}", f"{APT_ALL}   (or copy the file into {F.REPO_FONTS}/)")
            continue
        exact = src == "macOS" or src.startswith("drop-in") or (src == "Windows" and key in SAME_DESIGN_ON_WINDOWS)
        say("PASS" if exact else "WARN", f"font {key:21s} -> {path}  [{src}{'' if exact else ', stand-in'}]",
            "" if exact else f"for the Mac look copy {_wanted(F, key)} into {F.REPO_FONTS}/")
    # the one that shows in every frame: the burned-in captions
    try:
        path, _i, src = F.resolve("rounded_bold")
    except F.FontNotFound:
        return
    if src == "macOS" or src.startswith("drop-in") or src == "Windows":
        say("PASS", f"caption font matches the Mac films (Arial Rounded MT Bold from {src}): nothing to copy")
        return
    win = [Path(d) for d in ([os.environ["TOON_WINDOWS_FONTS"]] if os.environ.get("TOON_WINDOWS_FONTS") else [])
           + list(F.WIN_DIRS)]
    seen = [d for d in win if d.is_dir()]
    if seen:
        why = (f"{seen[0]} has no ARLRDBD.TTF (Arial Rounded MT Bold comes with Microsoft Office, not with Windows)")
    else:
        why = "no Windows fonts folder is visible from here"
    say("WARN", f"caption font is a stand-in ({Path(path).name}): captions will not match the Mac films; {why}",
        f"copy the Mac's '/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf' (or ARLRDBD.TTF from a PC with "
        f"Office) into {F.REPO_FONTS}/ , then run this check again")


def _wanted(F, key) -> str:
    _desc, mac, win, _ = F.FONTS[key]
    names = [Path(p).name + (f" (face {i})" if Path(p).suffix == ".ttc" else "") for p, i in mac[:1]] + list(win)
    return " or ".join(names)


def check_models() -> None:
    need = {"kokoro-v1.0.onnx": 325532387, "voices-v1.0.bin": 28214398}
    for name, size in need.items():
        p = MODELS / name
        if not p.exists():
            say("FAIL", f"Kokoro model {name} missing",
                f"mkdir -p '{MODELS}' && curl -L -o '{p}' "
                f"https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{name}")
        else:
            s = p.stat().st_size
            say("PASS" if s == size else "WARN", f"Kokoro {name}: {s / 1e6:.1f} MB" + ("" if s == size else
                f" (expected {size} bytes)"), "re-copy it from the bundle")
    t = MODELS / "kokoro-v1.0-timed.onnx"
    say("PASS", f"Kokoro timed model: {'present' if t.exists() else 'not yet built (narrate.py makes it on first use, ~330 MB)'}")


def mem_gb() -> float:
    try:
        if sys.platform == "darwin":
            return int(run(["sysctl", "-n", "hw.memsize"])[1].strip()) / 2 ** 30
        for l in Path("/proc/meminfo").read_text().splitlines():
            if l.startswith("MemTotal:"):
                return int(l.split()[1]) / 2 ** 20
    except (OSError, ValueError):
        pass
    return 0.0


def check_resources() -> None:
    cpus = os.cpu_count() or 1
    ram = mem_gb()
    by_ram = int((ram - BASE_GB) // WORKER_GB) if ram else 1
    w = max(1, min(MAX_WORKERS, cpus - 1 if cpus > 2 else 1, by_ram))
    st = "PASS" if ram >= BASE_GB + WORKER_GB else "FAIL"
    fix = ("WSL2 gets half the PC's RAM by default: raise it in %UserProfile%\\.wslconfig ([wsl2] memory=12GB), "
           "then `wsl --shutdown`") if wsl() else "close other programs or use --workers 1"
    say(st, f"{cpus} CPUs, {ram:.1f} GB RAM -> render with --workers {w}", fix)
    du = shutil.disk_usage(ROOT)
    free = du.free / 2 ** 30
    have = sum(f.stat().st_size for d in [ROOT / "films" / "pet-rock" / "fit", TOON / ".cache"] if d.exists()
               for f in d.rglob("*") if f.is_file() and ("cache" in f.parts or "sprites" in f.parts or ".cache" in f.parts)) / 2 ** 30
    need = max(0.0, CACHE_NEED_GB - have)
    say("PASS" if free > need + 2 else "FAIL",
        f"disk: {free:.0f} GB free; caches present {have:.1f} GB, a cold pet-rock render adds up to {need:.1f} GB",
        "free some space (WSL2: the Ubuntu disk grows on C:)")


def toon_env() -> tuple[list[str], dict]:
    env = dict(os.environ, PYTHONPATH=".")
    uv = shutil.which("uv")
    return ([uv, "run", "--frozen", "python"] if uv else [sys.executable]), env


def check_imports() -> bool:
    py, env = toon_env()
    code, out = run(py + ["-c", "import numpy, cv2, PIL, scipy, skimage; import toon.films.pet_rock.film as f; "
                                "print('frames', f.total_frames)"], cwd=TOON, env=env, timeout=900)
    if code == 0:
        say("PASS", f"import toon.films.pet_rock.film ({out.strip().splitlines()[-1]})")
        return True
    say("FAIL", "import toon.films.pet_rock.film failed:\n      " + "\n      ".join(out.strip().splitlines()[-6:]),
        f"cd '{TOON}' && uv sync --frozen")
    return False


COMPARE = r"""
import sys, numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float)
b = np.asarray(Image.open(sys.argv[2]).convert("RGB")).astype(float)
d = np.abs(a - b)
print(f"{d.mean():.4f} {(d.max(2) > 24).mean() * 100:.3f}")
"""


def check_render() -> None:
    ref = REF / f"pet_rock_{REF_FRAME:04d}.png"
    if not ref.exists():
        say("WARN", f"no reference still {ref}", "skip: the bundle ships dist/ref_stills")
        return
    out = ROOT / "dist" / "check_setup" / f"pet_rock_{REF_FRAME:04d}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    py, env = toon_env()
    import time
    t = time.time()
    code, log = run(py + ["-m", "toon.stage.render", "toon.films.pet_rock.film", "--still", str(REF_FRAME), "-o", str(out)],
                    cwd=TOON, env=env, timeout=3600)
    dt = time.time() - t
    if code != 0:
        say("FAIL", "test render failed:\n      " + "\n      ".join(log.strip().splitlines()[-8:]),
            "fix the FAIL lines above first")
        return
    code, cmp = run(py + ["-c", COMPARE, str(ref), str(out)], cwd=TOON, env=env)
    try:
        mad, big = map(float, cmp.split()[-2:])
    except ValueError:
        say("FAIL", f"could not compare the still: {cmp.strip()[-300:]}")
        return
    # same machine and fonts: 0. Other fonts / rsvg builds: the caption and prop lettering change shape.
    st = "PASS" if mad < 1.0 else ("WARN" if mad < 6.0 else "FAIL")
    say(st, f"rendered pet-rock frame {REF_FRAME} in {dt:.0f}s (cold caches take longer): mean abs diff "
            f"{mad:.2f}/255 vs the Mac reference, {big:.2f}% of pixels differ by >24 ({out})",
        "a WARN is the font stand-ins (see the font lines); a FAIL means a real difference: compare the two PNGs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the import and test-render checks")
    ap.add_argument("--windows-fonts", metavar="DIR", help="look for Windows fonts here before /mnt/c/Windows/Fonts "
                                                              "(same as setting TOON_WINDOWS_FONTS)")
    a = ap.parse_args()
    if a.windows_fonts:
        os.environ["TOON_WINDOWS_FONTS"] = a.windows_fonts
    print(f"video-system setup check: {ROOT}\n")
    check_os()
    check_python_uv()
    check_tools()
    check_fonts()
    check_models()
    check_resources()
    if not a.quick and all(s != "FAIL" for s, _ in results):
        if check_imports():
            check_render()
    elif not a.quick:
        say("WARN", "skipped the import and test-render checks: fix the FAIL lines first, then run again")
    fails = [w for s, w in results if s == "FAIL"]
    warns = [w for s, w in results if s == "WARN"]
    print(f"\n{'FAIL' if fails else 'PASS'}: {len(results) - len(fails) - len(warns)} passed, {len(warns)} warnings, "
          f"{len(fails)} failed")
    if fails and is_linux():
        print(f"\nall Ubuntu packages at once:\n  {APT_ALL}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
