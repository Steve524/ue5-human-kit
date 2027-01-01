"""Mars, in black ruffles, white lace and boots: grey eyes under a winged line, a layered cut with red ends. The face is a finished one, drawn by hand and not taken from anybody."""

skin = "young_caucasian_female"                # for the body; the face brings its own
face = dict(head="mars")                       # a ready face, with its own paint and eyes: no seed

hair = dict(style="shag", melanin=.92, redness=.25, tips=(.22, .012, .018), brows=None)    # the brows are painted

body = dict(gender=0, age=.5, weight=.4)
shirt, shirt_colour = "puff_blouse", (.02, .019, .022)
trousers, trousers_colour = "frilled_skirt", (.012, .011, .014)
shoes = "lace_boots"
socks, socks_colour, sock_ruffles = .42, (.65, .63, .62), 3
lace, trim_colour = True, (.75, .73, .72)
accessories = ["lace_headdress", "side_bows"]
complexion = dict(freckles=0, pores=.4, life=0, light=1.45)    # as clean as a drawing
