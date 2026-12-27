"""Omar, 34, fixes boats: black hair cropped at the sides, full short beard, red plaid shirt, jeans, ankle boots. Strong."""

# The head: "Casual Man in Black T-Shirt and Jeans" by restore50, CC BY 4.0.
source = "d141f45d69c0402ea4ee069b9ce0bb74"

head = dict(
    turn=(-2, 0, 3),
    eyes=((460, 398), (618, 398)),
    cut=((400, 712), (685, 575)),
    apart=.0322,
    # Cropped head, and the beard: dark below the nose, but neither nostrils nor lips.
    hairy=lambda c, sat, X, Y, Z: (c < .45) & ((Y > -.050) & (Z > EYES[2] - .12) | (Z > EYES[2] + .045) | (np.abs(X) > .052) & (Z > EYES[2]) | (Z < EYES[2] - .055)),
    moves=[((.002, 0, 0), (.014, .008, 0), (.012, .02, .014)),           # a broader nose
           ((0, -.003, .001), (0, .014, .022), (.011, .018, .013)),      # with a higher bridge
           ((-.003, 0, 0), (.055, .060, -.040), (.03, .05, .03))],       # slimmer cheeks
    hair=((.018, .014, .012), (.055, .045, .038), .05),
)

body = dict(gender=1, age=.57, muscle=.62, weight=.52, height=.56, proportions=.6, race=(0, 0, 1))
shoulders = (.184, .254)
wrinkles = .4

shirt, shirt_colour = "flannel", (.30, .045, .035)
trousers, trousers_colour = "straight_jeans", (.035, .045, .075)
shoes = "ankle_boots"
