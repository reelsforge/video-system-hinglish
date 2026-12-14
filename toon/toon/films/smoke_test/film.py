"""smoke-test: the whole film.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.smoke_test.film --workers 4

Writes films/smoke-test/out/smoke_test.mp4 with films/smoke-test/audio/mix.wav (or scratch_mix.wav until the final mix).
"""
from toon.films.pet_rock import gary, props, sets_a
from toon.films.smoke_test import shots
from toon.films.smoke_test.common import film_globals


def _sets():
    sets_a.prewarm(("bar", "desk"))       # add sets_b.prewarm(("beach", "store", "xmas", "tv")) when shots use them


globals().update(film_globals(shots.SHOTS, "smoke_test.mp4",
                              prewarms=(gary.prewarm, props.prewarm, _sets, shots.prewarm)))
