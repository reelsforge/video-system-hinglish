"""raju-test: the whole showcase film."""
from toon.films.pet_rock import sets_a
from toon.films.indian_cast import raju
from toon.films.raju_test import shots
from toon.films.raju_test.common import film_globals


def _sets():
    sets_a.prewarm(("desk",))


globals().update(film_globals(shots.SHOTS, "raju_test.mp4",
                              prewarms=(raju.prewarm, _sets, shots.prewarm)))
