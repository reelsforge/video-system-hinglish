"""fevicol-bond: combined shots from shots_a and shots_b."""
from toon.films.fevicol_bond import shots_a, shots_b

SHOTS = shots_a.SHOTS + shots_b.SHOTS


def prewarm():
    shots_a.prewarm()
    shots_b.prewarm()
