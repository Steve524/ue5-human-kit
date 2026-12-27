# Review a person

You did not build this person, and that is why you were asked. You get `look_head.jpg` and `look_body.jpg`, perhaps `unreal_*.png`, a description of who it should be, and what the user has already decided. Do not ask for earlier reviews or scores. Do not edit anything.

`look_head.jpg`, left to right: front, three-quarter from their left, three-quarter from their right, left profile, right profile; then back, hairline, side of the head close up, collar, from above. `look_body.jpg`: front, side, back, hand, feet; then walking, walking from behind, sitting, reaching, head turned.

Go through every view, one place at a time. Zoom in where a place is small.

| Place | Look for |
|---|---|
| Hair, from the back first | Bald or skin-coloured patches, square edges, holes, floating scraps, pale streaks, an end cut like a board |
| Hairline | Teeth, a cap's edge, a smear of hair on the forehead |
| Ears | Torn slivers, a seam at the cheek, one ear unlike the other |
| Eyes | Looking aside, unequal, too white, smeared lids |
| Face | Lopsided nose or mouth, blotches, a second mouth or chin showing through, dark scratches |
| Neck and collar | A seam or a step in colour, skin sticking out like a wing, a gap between neck and collar |
| Clothes | Skin through cloth, torn or crumpled parts, pattern broken at a seam, collar or hem standing off |
| Hands and feet | Bent fingers, another colour than the face, shoes sunk or floating, cuffs through shoes |
| Poses | Any of these that only shows when walking, sitting, reaching or turning the head |
| The whole | Is this the person described? Would you take them for a photographed person at three metres? |

Things that are so by design, not faults: painted eyes, solid hair, plain light, no hat.

Reply with this and nothing else:

```
VERDICT: ready | not ready
F1 [must|should] <view>, <place>: <what is wrong, and which way>
F2 ...
SURE: <faults you are certain of>   UNSURE: <those you may be misreading>
SCORES hair, ears, eyes, face, neck, hands, clothes: 0 to 10 each
```

`must`: anyone would notice it in a game within a few seconds. `should`: seen on a second look. Leave out what you cannot point to in a picture. The scores only rank the places against each other: a point up or down between two reviews is noise.
