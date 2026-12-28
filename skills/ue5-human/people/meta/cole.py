"""Cole, 29, runs the coffee cart: blond hair brushed back, sides cropped, stubble, dark blue shirt, jeans, white tennis shoes. Slim, long jaw."""

preset = "Victor"
face = dict(mix=dict(Orlando=.3), chin_length=4.5, jaw_width=-1, chin_width=-1, cheeks=-2, nose_length=1.5, nose_width=1, uneven=.6)
skin = dict(tone=.20, red=.72, wrinkles=0, stubble=.6, marks=.5, freckles=.15, flush=.5, shine=.45)
eyes = dict(warm=.10, light=.45, iris=7)
hair = dict(style="Hair_S_SlickBack", melanin=.24, redness=.35, beard=dict(style="Beard_S_Stubble", melanin=.36), moustache=dict(style="Mustache_S_Stubble", melanin=.36), brows=dict(style="Eyebrows_M_Natural", melanin=.5), lashes="Eyelashes_S_Fine")

body = dict(gender=1, age=.54, muscle=.50, weight=.40, height=184)

shirt, shirt_colour = "button_up", (.07, .11, .20)
trousers, trousers_colour = "straight_jeans", (.05, .07, .12)
shoes = "tennis"
