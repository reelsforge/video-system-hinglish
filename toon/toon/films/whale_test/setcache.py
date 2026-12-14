"""Put the whale-test sets and props behind toon.stage's memory-mapped sprite cache, without editing
sets.py / props.py: their sprite builders are swapped (module attributes) for cached versions, so the
parent builds each set once and every render worker just maps the files (shared pages, fast start).

Cache keys include the source of sets.py, props.py, palette.py and toon/draw/*.py, so any drawing change
rebuilds automatically. Call install() once per process before using the sets.
"""
from __future__ import annotations

from pathlib import Path

from toon.films.whale_test import cast, props, sets
from toon.stage.spritecache import cached_call

HERE = Path(__file__).resolve().parent
DRAW = sorted((HERE.parents[1] / "draw").glob("*.py"))
SET_DEPS = [HERE / "sets.py", HERE / "props.py", HERE / "palette.py", *DRAW]
CAST_DEPS = [HERE / "cast.py", HERE / "cast2.py", HERE / "palette.py", *DRAW]

_ORIG: dict = {}
_DONE = [False]


def _zmap_a(key):
    return sets.Z_A["sail" if key.startswith("sail") else key]


def _zmap_b(key):
    return sets.Z_B[key]


def _zmap_c(key):
    return sets.Z_C["shark" if key.startswith("shark") else key]


# builders (module-level so their cache keys stay stable: they hash THIS file, not film.py)
def a_sprites(lod_name: str = "close"):
    return {k: L.sprite for k, L in _ORIG["a_layers"](lod_name).items()}


def b_sprites():
    return {k: L.sprite for k, L in _ORIG["b_layers"]().items()}


def c_sprites():
    return {k: L.sprite for k, L in _ORIG["c_layers"]().items()}


def prop_sprites():
    return dict(_ORIG["props.sprites"]())


def band(spec):
    return _ORIG["band_sprite"](spec)


def b_sky_sea():
    return tuple(_ORIG["_b_sky_sea"]())


def fg_rope():
    return _ORIG["_fg_rope_sprite"]()


def cast_sprites(lod: str = "close"):
    return dict(_ORIG["cast.build_sprites"](lod))


def _layers(sprites: dict, zmap) -> dict:
    return {k: sets.Layer(k, zmap(k), sp) for k, sp in sprites.items()}


def install() -> None:
    if _DONE[0]:
        return
    _ORIG["a_layers"] = sets.a_layers
    _ORIG["b_layers"] = sets.b_layers
    _ORIG["c_layers"] = sets.c_layers
    _ORIG["band_sprite"] = sets.band_sprite
    _ORIG["_b_sky_sea"] = sets._b_sky_sea
    _ORIG["_fg_rope_sprite"] = sets._fg_rope_sprite
    _ORIG["props.sprites"] = props.sprites
    _ORIG["cast.build_sprites"] = cast.build_sprites
    memo: dict = {}

    def once(key, fn):
        if key not in memo:
            memo[key] = fn()
        return memo[key]

    sets.a_layers = lambda lod_name="close": once(("a", lod_name), lambda: _layers(
        cached_call(a_sprites, lod_name, deps=SET_DEPS), _zmap_a))
    sets.b_layers = lambda: once(("b",), lambda: _layers(cached_call(b_sprites, deps=SET_DEPS), _zmap_b))
    sets.c_layers = lambda: once(("c",), lambda: _layers(cached_call(c_sprites, deps=SET_DEPS), _zmap_c))
    sets.band_sprite = lambda spec: once(("band", spec), lambda: cached_call(band, spec, deps=SET_DEPS))
    sets._b_sky_sea = lambda: once(("bss",), lambda: cached_call(b_sky_sea, deps=SET_DEPS))
    sets._fg_rope_sprite = lambda: once(("rope",), lambda: cached_call(fg_rope, deps=SET_DEPS))
    props.sprites = lambda: once(("props",), lambda: cached_call(prop_sprites, deps=SET_DEPS))

    def build(lod: str = "close"):
        if lod not in cast._SPRITES or not getattr(cast._SPRITES[lod]["torso"].rgba, "filename", None):
            cast._SPRITES[lod] = cached_call(cast_sprites, lod, deps=CAST_DEPS)
        return cast._SPRITES[lod]

    cast.build_sprites = build
    _DONE[0] = True


def prewarm() -> None:
    install()
    cast.build_sprites("close")
    cast.build_sprites("wide")
    from toon.films.whale_test import cast2  # the redesigned captain caches itself (cast2.py + kit hash)
    cast2.build_sprites("close")
    cast2.build_sprites("wide")
    sets.a_layers("close")
    sets.a_layers("far")
    sets.b_layers()
    sets.c_layers()
    sets._b_sky_sea()
    sets._fg_rope_sprite()
    props.sprites()
    for spec in sets._a_band_specs(False) + sets._a_band_specs(True) + sets._b_band_specs():
        sets.band_sprite(spec)
