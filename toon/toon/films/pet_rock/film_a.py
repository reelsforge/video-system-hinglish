"""Pet Rock, first half only (S1-S15): the test film for shots_a.  Render frames 0:R["S15"][1]."""
from toon.films.pet_rock import cast, gary, props, sets_a, sets_b, shots_a
from toon.films.pet_rock.common import film_globals

globals().update(film_globals(shots_a.SHOTS, "pet_rock_a.mp4",
                              prewarms=(gary.prewarm, cast.prewarm, props.prewarm, sets_a.prewarm, sets_b.prewarm,
                                        shots_a.prewarm)))
