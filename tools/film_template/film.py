"""__SLUG__: the whole film.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.__MODULE__.film --workers 4

Writes films/__SLUG__/out/__MODULE__.mp4 with films/__SLUG__/audio/mix.wav (or scratch_mix.wav until the final mix).
"""
from toon.films.pet_rock import gary, props, sets_a
from toon.films.__MODULE__ import shots
from toon.films.__MODULE__.common import film_globals


def _sets():
    sets_a.prewarm(("bar", "desk"))       # add sets_b.prewarm(("beach", "store", "xmas", "tv")) when shots use them


globals().update(film_globals(shots.SHOTS, "__MODULE__.mp4",
                              prewarms=(gary.prewarm, props.prewarm, _sets, shots.prewarm)))
