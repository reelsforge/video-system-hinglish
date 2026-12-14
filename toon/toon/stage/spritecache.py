"""Disk cache for rasterised sprites, so render workers do not each redraw the cast.

    from toon.stage.spritecache import cached_sprite

    @cached_sprite
    def head(expr: str = "neutral") -> Sprite: ...      # Sprite, or a list/tuple/dict of Sprites

The key is the function's module + name + arguments + a hash of the source FILE that defines it,
so editing the drawing code invalidates its entries automatically. Entries live in
`toon/.cache/sprites/` (override with TOON_SPRITE_CACHE=dir, disable with TOON_SPRITE_CACHE=off).
encode.render_film calls `film.prewarm()` (or builds the first frame of every shot) in the parent
before starting workers, so the cache is filled exactly once; workers then just load .npy files.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

from ..core import Sprite

_DEFAULT_DIR = Path(__file__).resolve().parents[2] / ".cache" / "sprites"
_FILE_HASH: dict[str, str] = {}


def cache_dir() -> Path | None:
    v = os.environ.get("TOON_SPRITE_CACHE")
    if v and v.lower() in ("off", "0", "no"):
        return None
    d = Path(v) if v else _DEFAULT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _src_hash(fn) -> str:
    try:
        path = inspect.getsourcefile(fn) or ""
    except TypeError:
        path = ""
    if path not in _FILE_HASH:
        try:
            _FILE_HASH[path] = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
        except OSError:
            _FILE_HASH[path] = "nofile"
    return _FILE_HASH[path]


def _npsave(path: str, arr) -> None:
    tmp = f"{path}.tmp{os.getpid()}.npy"
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)  # atomic: a concurrent reader never maps a half-written file


def _save(base: Path, obj, args: str = "") -> None:
    from .compose import build_pyramid

    def one(sp: Sprite, tag: str):
        _npsave(f"{base}_{tag}.npy", sp.rgba)
        levels = build_pyramid(sp.rgba)  # premultiplied mips, memory-mapped by every worker
        for L, lv in enumerate(levels):
            _npsave(f"{base}_{tag}_pm{L}.npy", lv)
        return {"name": sp.name, "pivot": list(map(float, sp.pivot)), "ppu": float(sp.px_per_unit), "tag": tag,
                "levels": len(levels)}

    if isinstance(obj, Sprite):
        meta = {"kind": "one", "items": [one(obj, "0")]}
    elif isinstance(obj, (list, tuple)):
        meta = {"kind": type(obj).__name__, "items": [one(s, str(k)) for k, s in enumerate(obj)]}
    elif isinstance(obj, dict):
        meta = {"kind": "dict", "keys": list(obj.keys()), "items": [one(s, str(k)) for k, s in enumerate(obj.values())]}
    else:
        return
    meta["args"] = args
    tmp = Path(f"{base}.json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(meta))
    tmp.replace(f"{base}.json")  # atomic: readers only see complete entries


def _load(base: Path):
    """Memory-mapped load: workers share the pages; the compositor gets the premultiplied mips."""
    from .compose import register_pyramid
    meta = json.loads(Path(f"{base}.json").read_text())
    sps = []
    for m in meta["items"]:
        rgba = np.load(f"{base}_{m['tag']}.npy", mmap_mode="r")
        if m.get("levels"):
            register_pyramid(rgba, [np.load(f"{base}_{m['tag']}_pm{L}.npy", mmap_mode="r") for L in range(m["levels"])])
        sps.append(Sprite(m["name"], rgba, tuple(m["pivot"]), m["ppu"]))
    if meta["kind"] == "one":
        return sps[0]
    if meta["kind"] == "dict":
        return dict(zip(meta["keys"], sps))
    return tuple(sps) if meta["kind"] == "tuple" else sps


def _deps_hash(deps) -> str:
    h = hashlib.sha1()
    for p in sorted(str(x) for x in deps):
        try:
            h.update(Path(p).read_bytes())
        except OSError:
            h.update(p.encode())
    return h.hexdigest()[:12]


def cached_sprite(fn=None, *, deps=()):
    """Decorator (optionally `@cached_sprite(deps=[files...])`: extra source files whose contents
    invalidate the cache, e.g. the drawing kit a builder depends on)."""
    if fn is None:
        return lambda f: cached_sprite(f, deps=deps)
    mem: dict = {}
    dep_h = _deps_hash(deps) if deps else ""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = repr((args, sorted(kwargs.items())))
        if key in mem:
            return mem[key]
        d = cache_dir()
        if d is None:
            mem[key] = fn(*args, **kwargs)
            return mem[key]
        h = hashlib.sha1(f"{fn.__module__}.{fn.__qualname__}|{key}|{_src_hash(fn)}|{dep_h}".encode()).hexdigest()[:20]
        base = d / f"{fn.__qualname__.replace('.', '_')}_{h}"
        if Path(f"{base}.json").exists():
            try:
                mem[key] = _load(base)
                return mem[key]
            except Exception as e:  # corrupt entry: rebuild
                print(f"spritecache: rebuilding {base.name} ({e})", file=sys.stderr)
        obj = fn(*args, **kwargs)
        try:
            _prune(d, fn.__qualname__.replace('.', '_'), key, keep=base.name)
            _save(base, obj, key)
            obj = _load(base)  # use the shared memory-mapped copy from now on
        except OSError as e:
            print(f"spritecache: could not save {base.name} ({e})", file=sys.stderr)
        mem[key] = obj
        return obj

    wrapper.cache_clear = mem.clear
    return wrapper


def _tag(base: Path, key: str) -> None:
    meta = json.loads(Path(f"{base}.json").read_text())
    meta["args"] = key
    Path(f"{base}.json").write_text(json.dumps(meta))


def _prune(d: Path, qual: str, key: str, keep: str) -> None:
    """Delete stale entries of the same builder and arguments (older source / deps hashes)."""
    for j in d.glob(f"{qual}_*.json"):
        if j.stem == keep:
            continue
        try:
            if json.loads(j.read_text()).get("args") != key:
                continue
        except (OSError, ValueError):
            continue
        for f in d.glob(f"{j.stem}_*.npy"):
            f.unlink(missing_ok=True)
        j.unlink(missing_ok=True)


def cached_call(fn, *args, deps=(), **kwargs):
    """Disk-cache an existing sprite builder without decorating it at its definition
    (e.g. cached_call(cast.build_sprites, "close", deps=[...kit files...]))."""
    k = (fn, tuple(sorted(map(str, deps))))
    w = _WRAPPED.get(k)
    if w is None:
        w = _WRAPPED[k] = cached_sprite(fn, deps=deps)
    return w(*args, **kwargs)


_WRAPPED: dict = {}
