"""million-pixel: the whole film.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.million_pixel.film --workers 4
"""
from toon.films.pet_rock import cast, gary, props, sets_a, sets_b
from toon.films.million_pixel import shots
from toon.films.million_pixel.common import film_globals


def _sets():
    sets_a.prewarm(("bar", "desk"))
    sets_b.prewarm(("tv",))


globals().update(film_globals(shots.SHOTS, "million_pixel.mp4",
                              prewarms=(gary.prewarm, cast.prewarm, props.prewarm, _sets, shots.prewarm)))
