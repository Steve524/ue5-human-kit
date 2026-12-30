# Ready faces

A finished face for the open route: `face = dict(head="mars")`.

| File | Who | Made with |
|---|---|---|
| `mars.npz` | Mars, by Steven | [GNM](https://github.com/google/GNM), Google's model of heads (Apache-2.0, [GNM.LICENSE](GNM.LICENSE)), reshaped and painted by hand |

What a file holds, in metres, face to -Y, z up:

| Name | What |
|---|---|
| `skin` | where each of the 11,248 skin points of the kit's head lies on this face |
| `whole`, `R`, `size` | all points of the kit's head laid on it whole, and the turn and size that did it |
| `eyes` | per eye, left first: middle and radius of the ball, middle of the iris |
| `face`, `back` | its paint on the kit's two sheets, row 0 at the bottom; the fourth channel says how sure each place is |
| `iris` | the front of an eye, as wide as the ball |
| `bare`, `tone` | its skin without paint in linear light, and the colour that skin has to have in Unreal |
