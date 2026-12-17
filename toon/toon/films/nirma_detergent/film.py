"""nirma-detergent: the whole film.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.nirma_detergent.film --workers 4
"""
from toon.films.pet_rock import cast, gary, props, sets_a, sets_b
from toon.films.nirma_detergent import shots
from toon.films.nirma_detergent.common import film_globals


def _sets():
    sets_a.prewarm(("bar", "desk"))
    sets_b.prewarm(("store", "tv"))


globals().update(film_globals(shots.SHOTS, "nirma_detergent.mp4",
                              prewarms=(gary.prewarm, cast.prewarm, props.prewarm, _sets, shots.prewarm)))
