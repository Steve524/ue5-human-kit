"""Frank, 66, keeps the harbour: grey hair combed to one side, heavy face, grey-blue plaid shirt, brown trousers, oxfords. Broad and heavy."""

preset = "Bruce"
face = dict(mix=dict(Walter=.4, Jorge=.3), jowls=4, double_chin=5, cheeks=3, jaw_width=3, neck_width=6, nose_width=2, nose_length=1.5, lids=1, uneven=.8)
skin = dict(tone=.34, red=.75, wrinkles=1, stubble=.3, marks=1, flush=.6, shine=.5)
eyes = dict(warm=.15, light=.6, iris=5, veins=.8)
hair = dict(style="Hair_S_SideSweptFringe", melanin=.35, redness=.1, white=.85, brows=dict(style="Eyebrows_L_Scraggly", melanin=.45, white=.5), lashes="Eyelashes_S_Sparse")

body = dict(gender=1, age=.74, muscle=.55, weight=.78, height=177)

shirt, shirt_colour = "flannel", (.10, .14, .20)
trousers, trousers_colour = "cargo", (.075, .055, .035)
shoes = "oxford"
