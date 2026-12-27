"""Irma, about 27: brown shoulder-length hair, white tee, slim jeans, tennis shoes. Copy this file to start another MetaHuman; unreal/meta_looks.py says what every value does."""

preset = "Vivian"        # the face to start from
face = dict(mix=dict(Jelena=.45), nose_length=-1.5, nose_width=1, cheeks=-1.5, chin_width=1.5, brow_height=-1, eyes_apart=1, mouth_width=1.5, uneven=.5)    # millimetres
skin = dict(tone=.24, red=.62, wrinkles=0, marks=.5, freckles=.25, flush=.4, shine=.4)
eyes = dict(warm=.78, light=.35, iris=4)
hair = dict(style="Hair_M_BobStraight", melanin=.56, redness=.6, brows="Eyebrows_M_Natural", lashes="Eyelashes_S_Fine")

body = dict(gender=0, age=.52, muscle=.45, weight=.45, height=168)

shirt, shirt_colour = "tee", (.45, .45, .44)
trousers, trousers_colour = "slim_jeans", (.05, .07, .12)
shoes = "tennis"
