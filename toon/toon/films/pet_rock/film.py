"""Pet Rock (1975): the whole film, 30 shots, about 61 s at 24 fps.

    cd toon && PYTHONPATH=. uv run python -m toon.stage.render toon.films.pet_rock.film --workers 4
"""
from toon.films.pet_rock import cast, gary, props, sets_a, sets_b, shots_a, shots_b
from toon.films.pet_rock.common import film_globals

globals().update(film_globals(shots_a.SHOTS + shots_b.SHOTS, "pet_rock.mp4",
                              prewarms=(gary.prewarm, cast.prewarm, props.prewarm, sets_a.prewarm, sets_b.prewarm,
                                        shots_a.prewarm, shots_b.prewarm)))
