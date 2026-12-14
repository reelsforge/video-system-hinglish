"""million-pixel: combined SHOTS and prewarm from shots_a and shots_b."""
from toon.films.million_pixel import shots_a, shots_b

SHOTS = shots_a.SHOTS + shots_b.SHOTS


def prewarm():
    shots_a.prewarm()
    shots_b.prewarm()
