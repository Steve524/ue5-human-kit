"""Kofi, 31, drives a tram: cropped black hair, a broad calm face, brown eyes. Tee, twill trousers, sneakers."""

# The skin: "African Male Bust" by Nick Scott, CC BY 4.0.
source = "99e84a66505544d0b100516da6303eb8"

face = dict(seed=12, own=.35, uneven=.3, jaw_width=3, brow=1.5, nose_width=1.5)
eyes = dict(colour=(.055, .026, .012))
hair = dict(style="buzz", melanin=.97, redness=.4)

body = dict(gender=1, age=.55, muscle=.62, weight=.5, height=.58, proportions=.6, race=(1, 0, 0))
shirt, shirt_colour = "tee", (.42, .40, .35)
trousers, trousers_colour = "twill", (.10, .085, .06)
shoes = "sneakers"
