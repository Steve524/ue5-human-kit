"""Jonas, about 45, teaches woodwork: a long freckled nose, a lined forehead, light eyes. Plaid shirt, jeans, ankle boots."""

# The skin: "Realistic Human Head" by Kuutti Siitonen, CC BY 4.0. It has eyes of its own, so it needs no marks.
source = "329a051ef9ae4e24a941f879009fe7bd"

face = dict(seed=11, own=.35, uneven=.3)      # seed picks a face; own is how much of the source's shape stays
eyes = dict(colour=(.050, .085, .110))
hair = dict(style="side", melanin=.55, redness=.45, white=.15)

body = dict(gender=1, age=.66, muscle=.5, weight=.55, height=.56, proportions=.55, race=(0, 0, 1))
shirt, shirt_colour = "flannel", (.05, .10, .16)
trousers, trousers_colour = "straight_jeans", (.035, .045, .075)
shoes = "ankle_boots"
