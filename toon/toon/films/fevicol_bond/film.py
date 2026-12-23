"""fevicol-bond: the whole film.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.fevicol_bond.film --workers 4
"""
from toon.films.pet_rock import cast, props, sets_a, sets_b
from toon.films.indian_cast import raju
from toon.films.fevicol_bond import shots
from toon.films.fevicol_bond.common import film_globals


def _sets():
    sets_a.prewarm(("bar", "desk"))
    sets_b.prewarm(("store", "tv"))


globals().update(film_globals(shots.SHOTS, "fevicol_bond.mp4",
                              prewarms=(raju.prewarm, cast.prewarm, props.prewarm, _sets, shots.prewarm)))
