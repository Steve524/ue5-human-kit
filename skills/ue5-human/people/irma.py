"""Irma, about 27: brown shoulder-length hair, white tee, slim jeans, tennis shoes. The person this kit is tested with; copy her to start another.

Units are metres. x is out from the middle of the face, y back from its front, z up. Colours are linear light, 0 to 1.
"""

# The head: "Rust Orange Turtleneck Portrait" by restore50, CC BY 4.0. Its id is the end of its Sketchfab address.
source = "4619b3126ad34ece905508d696721a59"

head = dict(
    # Read off the pictures `human.py new irma` draws, in their pixels.
    turn=(22, 0, 0),                      # degrees that make the face look straight ahead: yaw, pitch, roll
    eyes=((432, 377), (597, 377)),        # the two pupils, in the front picture
    cut=((405, 680), (660, 640)),         # throat and nape, in the left picture: the neck is cut off along the line between them
    apart=.0312,                          # half the distance between the pupils
    long=True, down=1.50,                 # hair hangs below the cut, down to this height
    # Which points are hair. c: brightest channel, sat: saturation, X Y Z: place. marks_hair.jpg shows the answer in red.
    # Her skin is .95 and up, her hair .05 to .75: brightness tells them apart in front. Beside and behind the face everything is hair.
    hairy=lambda c, sat, X, Y, Z: (Z > EYES[2] - .165) & ((c < .88) & ((Y > -.05) & (np.abs(X) > .050) | (np.abs(X) > .058) | (Z > EYES[2] + .035) | (np.abs(X) > .040) & (Z > EYES[2] + .012) & (c < .60)) | (np.abs(X) > .064) & (Y > -.07) | (Y > .045)),
    # What of the source to drop: here its orange collar.
    waste=lambda c, sat, X, Y, Z: (Z < EYES[2] - .10) & (sat > .70),
    # Reshape the face until it is nobody's: ((outward, back, up), at (x, y, z) from the tip of the nose, so wide).
    moves=[((0, .003, .002), (0, .004, -.002), (.016, .014, .014)),      # a shorter nose
           ((-.003, 0, 0), (.052, .065, -.045), (.03, .05, .03))],      # slimmer cheeks
    gaze=(.105, .060, .030),              # the source looks aside: paint its eyes again, looking ahead, in this colour
    hair=((.105, .045, .022), (.150, .075, .040), .10),                 # the dark strands, the pale ones, how many are pale
)

# MakeHuman's own sliders, 0 to 1. gender 0 woman, 1 man. age .5 is 25 years, .75 about 57. race: African, Asian, Caucasian shares.
body = dict(gender=0, age=.52, muscle=.45, weight=.45, height=.58, proportions=.6, race=(0, 0, 1))
shoulders = (.164, .224)                  # half the width at the shoulder's end, and across one upper arm below it
wrinkles = .3

shirt, shirt_colour = "tee", (.45, .45, .44)
trousers, trousers_colour = "slim_jeans", (.05, .07, .12)
shoes = "tennis"
