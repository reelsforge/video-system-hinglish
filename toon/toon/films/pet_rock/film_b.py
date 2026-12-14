"""Pet Rock, second half only (S16-S30): the test film for shots_b.  Render frames R["S16"][0]:TOTAL."""
from toon.films.pet_rock import cast, gary, props, sets_a, sets_b, shots_b
from toon.films.pet_rock.common import film_globals

globals().update(film_globals(shots_b.SHOTS, "pet_rock_b.mp4",
                              prewarms=(gary.prewarm, cast.prewarm, props.prewarm, sets_a.prewarm, sets_b.prewarm,
                                        shots_b.prewarm)))
