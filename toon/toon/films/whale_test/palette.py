"""Locked palette for the whale test film. The set worker reuses these; do not add colours.

One blue (cobalt), one warm skin (sunburnt salmon) with its shade and light tones, the pales
(cream, lilac), the accents (gold, the green-black of the water shadow), and the two inks.
Shade on cream is lilac; shade on cobalt and gold is green-black or the skin shade.
"""

INK = "#170b08"        # warm sepia-black, every main line
INK_FINE = "#4d140a"   # finest strokes, drawn slightly see-through

COBALT = "#1f4fb8"     # sea, sky shadow, trousers, night
SKIN = "#ef7f68"       # sunburnt salmon, whole cast
SKIN_SHADE = "#c95349" # where something throws shade (also the burnt nose)
SKIN_LIGHT = "#ffae8f" # where fat or bone catches light, and the rim along a lit edge
CREAM = "#f4e7c6"      # sail, shirt, beard, teeth
LILAC = "#d8c7ea"      # eye whites, shade on cream
GOLD = "#e9b532"       # sun glints, the gold tooth, sun-bleached hair
DEEP = "#11261f"       # green-black: the shadow in the water, mouth interior, shade on cobalt

PALETTE = {
    "ink": INK,
    "ink_fine": INK_FINE,
    "cobalt": COBALT,
    "skin": SKIN,
    "skin_shade": SKIN_SHADE,
    "skin_light": SKIN_LIGHT,
    "cream": CREAM,
    "lilac": LILAC,
    "gold": GOLD,
    "deep": DEEP,
}

# Added by the set designer (the two extra set colours allowed for the whale test):
SKY = "#a9cfe8"        # pale day sky; also the light ripple lines on the sea
VIOLET = "#6352a8"     # blue-violet shadow on sunlit warm surfaces (wood, bamboo, thatch, sail shade)
PALETTE["sky"] = SKY
PALETTE["violet"] = VIOLET
