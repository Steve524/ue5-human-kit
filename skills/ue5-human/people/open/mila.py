"""Mila, 29, runs a flower stall: fair, green eyes, a light brown bob. White tee, slim jeans, tennis shoes."""

# The skin: "Rust Orange Turtleneck Portrait" by restore50, CC BY 4.0. A whole figure whose eyes are painted on, so it needs marks.
source = "4619b3126ad34ece905508d696721a59"
marks = dict(
    turn=(22, 0, 0),                      # degrees that make the face look straight ahead: yaw, pitch, roll
    eyes=((432, 377), (597, 377)),        # the two pupils, in marks_front.jpg
    hairy=lambda c, sat, X, Y, Z: (Z > EYES[2] - .165) & ((c < .88) & ((Y > -.05) & (np.abs(X) > .050) | (np.abs(X) > .058) | (Z > EYES[2] + .035) | (np.abs(X) > .040) & (Z > EYES[2] + .012) & (c < .60)) | (np.abs(X) > .064) & (Y > -.07) | (Y > .045)),
    waste=lambda c, sat, X, Y, Z: (Z < EYES[2] - .10) & (sat > .70),    # its orange collar
)

face = dict(seed=1, own=.35, uneven=.25, jaw_width=-4, nose_width=-1.5, nose_length=-1.5, brow=-1.5, lips=1)     # seed picks a face; the rest is in millimetres
eyes = dict(colour=(.060, .070, .030))
hair = dict(style="bob", melanin=.55, redness=.5)

body = dict(gender=0, age=.54, muscle=.45, weight=.45, height=.55, proportions=.6, race=(0, 0, 1))
shirt, shirt_colour = "tee", (.62, .62, .60)
trousers, trousers_colour = "slim_jeans", (.05, .07, .12)
shoes = "tennis"
