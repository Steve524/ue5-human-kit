# Lessons

Faults met while making people this way, and what cured them. Find the fault, apply the cure, look again. When you meet and cure a new one, add it here.

## What makes a person look photographed

1. Skin varies: red at nose, cheeks, ears and knuckles, yellow-grey on brow and jaw. One even tan looks made.
2. A shirt hangs from fixed points (collar, shoulder seam, belly) with a few long folds between them, not many small ripples.
3. Trousers stack at the shoe, crease at crotch and knee, and are paler on the thigh.
4. Pattern, seams, buttons and pocket edges give small true detail at every distance. A plain shirt gives none.
5. Hair is one mass with a soft, uneven edge.
6. Eyes sit in shadow under the brow, with heavy lids.
7. Faces are uneven: lines, folds from nose to mouth, one side unlike the other.
8. Weight sits low. The belly is widest at or below the navel and overhangs the belt, the shirt drops straight from its front, the arms are pushed out, the jaw goes into the neck. Scaling someone wide does not make them heavy.
9. Shoes have soles, creases and dust and stand flat under the trouser hem.
10. Two people end up alike: set each new one beside everyone else before import.

## In the person file

`hairy` and `waste` belong to `marks`, for a skin from a Sketchfab head whose eyes are painted on (OPEN.md, step 3).

| Fault | Cure |
|---|---|
| Hair colour on the forehead, temples or cheeks | The brightness limit in `hairy` is above the skin's. Take a value between the two that `new` prints |
| A pale or grey streak left on the skin | A lock that is brighter than `hairy` allows, or lies in a place it leaves out. Look for grey in `marks_hair.jpg` |
| A dark blob on a brow | `hairy` takes the brow's outer end or the shade beside it for hair. Keep it above `Z > EYES[2] + .05` there |
| The source's collar, straps or earrings on the neck | `waste`: by colour, and only below the jaw (`Z < EYES[2] - .10`), or a pale lower lip goes with it |
| Skin like porcelain, or blotched | `complexion`: `life` up or down. Ruddy: `red` below 0 |
| An older person looks thirty | `lines` in `complexion`, `age` past .7, `white` in `hair`, and a skin that is old itself. For a MetaHuman `wrinkles=1` and a mix of the old presets |
| A startled stare | `white` in `eyes` lower, `eye_size` below 0, a darker `colour` |
| Two people look like brother and sister | Another `seed` first, then `like_body` lower. Other hair alone does not do it |
| Cuffs tear over the shoes, laces in shards | A high shoe under slim trousers. Pick a low shoe or straight trousers |
| Everybody has the same strong body | Give each their own `muscle`, `weight` and `shoulders`; `muscle` near 1 on every woman looks mannish |

## In the engine, if you change it

**Cloth and body**
- Cloth jitters on an uneven mesh: smooth the movement, not the result.
- A fold from upper arm to ribs: never move the arm's own weights to the spine.
- Skin in wedges under a shirt's hem: deleting a point deletes its triangles, and large ones reached below the hem. Only points with no neighbour that stays may go.
- Loose jeans creased all over like crushed paper: cloth that resists being pushed together as much as being pulled buckles everywhere. It keeps a fiftieth (`SQUEEZE` in `cloth.py`). Tune cloth on loose clothes; tight ones hide it.
- A thick sole stood under the floor, because the ankle's height is the mannequin's: the shoe is pressed flat from 4.5 cm down. The kit's own boots keep their sole: the foot stands inside it and is not drawn.

**Clothes on anybody** (`wear.py`: a MetaHuman's body and an open person's own are dressed alike)
- Its skin hangs on twist and corrective bones that the game moves, hardly on the limbs' own. Cloth right on the skin needs exactly the weights of the triangle under it, or knees come through.
- Where limbs touch, the nearest skin is often another limb's: thigh and thigh, arm and ribs. Ask only the limb that the garment itself says the cloth belongs to.
- Torn open at the armpit or between the legs: one point of the cloth went with a limb and the next with another, 3 cm became 34 in a run. There the weights pass over along 12 cm of the cloth. Where a heavy person's limbs touch, cloth keeps clear of its own limb only, from the first step on, and its faces there have to be narrower than the fold.
- The check said PASS and the game showed holes, twice: the poses it counted in were tamer than Unreal's walk and run, and then only two moments of each. A hole as wide as a hand came and went within two frames. `poses.py` has every third frame of whole steps now. Look at the very frames that were played.
- Holes at the armpit and a flap at the fly of somebody who just stands: the standing pose was not among those counted. `sight()` now looks from all round as an eye does, for bare skin, the inside of cloth, and trousers folded over themselves. Points of skin alone do not tell a hole.
- Trousers are two legs only where they go in between them. Pushed apart in front they fold over themselves: a dark pocket at the fly.
- A pale diamond on a shirt was one face of 0.06 cm2, turned over: it spoils the light on every face it touches. Cloth that was pushed is spread along itself, but only in folds, or the pattern runs in waves.
- Lines like worms on the cloth were drawn: a crease along the level lines of a noise. A ridge under the chest is cloth that clings to the ribs; real cloth spans them, so it is ironed.
- A swirl behind the armpit of somebody who runs, like torn cloth, was in the normal map and not in the mesh: the fine cloth had crumpled where the arm hung, and the swing drew that picture open. Folds are not painted into an armpit or between the legs (`calm`). Look at shape and picture apart before you move a point.
- Where the legs part is where the skin runs across the middle, not the lowest skin at the middle: on people whose thighs touch that lies 5 cm lower, and cloth pushed off both thighs at once stays where it is.
- Cloth that is let out for skin nobody sees, inside a bent knee, shows as a lump once the leg is straight.
- Collars in strips and a shirt back under the skin: not the shirt's fault. Stood as the mannequin, the body had a hump, because `spine_05` lies 7 cm higher in the mannequin. The back goes there by its two ends, not joint by joint. Draw the body itself after every step before you mend the clothes.
- Cloth that is outside the skin is inside again once it has been subdivided. Lift the fine mesh too: cloth that starts inside stays inside.
- A shirt that puffs out round the hips as if over a cushion hung over a waistband that is cut away later. It hangs over the body padded with what stays, in one closed surface: a hem catches on any loose edge there.
- Its feet are larger: a shoe is made over them like on a last, and the cuffs give way to the shoe, never the shoe to the cuffs.
- Skin at the knee from afar: Unreal thins cloth as it rests, where a knee is flat, and takes away the points it bends by. Its settings for what is important do nothing. `bLockColorBounaries` works: points whose neighbour has another vertex colour stay, so the front of the knees is marked in blue. Only that: with elbows, shoulders and thighs held as well, too few points were left for the rest, and far more skin came through.
- Boots under trousers come through at the calf: what stands inside the leg is cut away.
- `export_geometry` needs a window: in a commandlet the editor crashes. Use the hidden editor.

**Clothes on an open person**
- Bare skin between the legs in a run, though every point was under cloth: MakeHuman gives one point to one leg and its neighbour to the other, and the skin between them stood out like a web. The body's own weights are evened out before anything is hung on it (`even_pulls`).
- A tee puffed up beside the neck: the skin there had been given to the collarbone and the shirt had not been told. What changes the body's weights changes the garments' too (`by_collarbone`).
- A collar stood off, and trousers had a shelf over the fly, for the sake of arms held straight up and of somebody who sits: in a fold of the body cloth is pushed out further every turn, and never clears. Those two poses may lift it by a centimetre.
- A hem in jags: a close shirt hung with its hem behind the waistband. The hem goes outside the outermost cloth, looked for from outside, for a fly and a pocket lie over the rest.
- A nipple stays after any smoothing over neighbours: the mesh is finest at the tip. The chest is laid on the surface that fits it a hand's breadth round (`plain` in `body.py`). A black blot between the legs was the same: a pocket of tiny faces, inside out, that spoiled the light round it.
- Dark stripes on trousers, a fox on a sweater: they were in the garment's own photograph. `picture` and `bumps` in `person.py` say how much of it is kept.

- The fitting said no skin came through and the finished sleeve had a tear: skin is left out by its points, so a triangle goes only if all three are marked, and a rim that the fitting had taken for gone was drawn. Fit to exactly what the material draws.
- Skin seen in a step is not yet a tear: one looks up a short sleeve. `sight()` tells what has come out through the cloth from what is only looked at.
- A MetaHuman failed in frames that are whole in the game: its helper bones move by Unreal's own rules, and here only go along. The numbers come out about twice too high, so it has a limit of its own (`EPIC`).
- A black blot between the legs in Unreal, whatever light, shadow or map was switched off: a narrow face that looks at the floor gets no light from the sky. Nothing about there is shaded as if it looked straight down (`lit_between`).
- A pale stripe at the fly was a painted stitch: some jeans have next to no room on their sheet at the crotch, and it was drawn out wide.
- A sleeve that ends in a frill has a lining turned in at the hem, which was put outside the skin along with the cloth (`unline`).
- Flecks of skin on a tight sleeve for a single frame, where Blender saw none: a millimetre of cloth lay over it, and Unreal bends skin and cloth that much unlike Blender. An open person's cloth keeps half a centimetre (`WIDE`), and as only a rim of their skin is drawn, that does not show.
- A collar stood 2 to 3 cm off the neck, limp, with the shoulder showing inside it: shirts are cut wide of the neck, and that gets a centimetre thinner when the head is sewn on. So it is drawn in after that (`collar_in`, called by `face.py`), all its layers together.
- A dark crescent like a second neckband inside a collar was the hem's own lining, 1.2 cm deep and seen from above. At a neckline it is a thin edge.
- A sweater's far side hung like a flap between the running legs: its hem ended below where they part. `level` draws an arched hem to one height, above that.
- Skin at the armpit of a heavy man who stands, though the steps were fine: the steps pull the cloth in that fold every way, and whichever turn came last decided. Standing has the last word (`STANDING`).

**Head**
- A seam between a new head and the old neck: no blending of colours hides it. Sew the two together into one skin, points shared, and let the head take the body's colour there.
- Take colour, normal and place from the nearest surface. Baking by rays left black patches.

**Bloodclay and Blender scripting**
- `bmesh.ops.delete` wants a list, not a set, and numbers points anew: collect them first.
- A new bmesh layer makes older element references void: add layers first.
- Smoothing over part of the edges shrinks unconnected points to zero: hold them with `still`.
- Closing small holes in clothes: only in shirts, and only in their large piece. The slits of trouser pockets belong there, and the rim of a pocket or a button looks like a hole; closed, they turn dark.
- Two copies of one mesh need not number their points alike: colour the copy you measured.
- Stop only the Blender you started, by its process id.

**Unreal**
- Keep the mannequin's rest pose (`update_skeleton_reference_pose` and `use_t0_as_ref_pose` off) and import normals, or its animations bend the person.
- Normal maps from Blender need their green channel flipped.
- No Nanite: it drops the vertex colours that hide covered skin.
- Two eyes at the back of the head, through the hair: see-through materials are drawn after hair unless their translucency pass is Before DOF. Look at everybody from behind, close up.
- Vertex colours that are the same everywhere are dropped too, and read as white: somebody with nothing on was a pair of eyes and a mouth, and every check passed. The material is told whether they wear anything.
- Slots stand in the order skin, clothes, shoes, head. With shoes in slot 1 people had skin-coloured feet.
- Skin that looks right in Blender goes pale in a low sun: judge it in Unreal.

**A MetaHuman from pictures (`engine/meta_like.py`)**
- The face has the right shape but sits a centimetre too high or too far forward, and `likeness` fails with all points off the same way: Epic's `import_from_template` moves the head unless its alignment is NONE.
- The points of the face finder agree better and better while the face gets less like the person: tried, by drawing the result and correcting it again. The finder draws every face towards an ordinary one and cannot see what is left. One pass is best.
- Drawings ask for bodies Epic's measures do not reach: a waist of 10 hundredths of the height came out at 12. The points are moved the rest of the way (`figure.reshaped`). Do not start or end that within a few rows, and smooth the whole change, not each turn of it: hips got a step and the back a bump, with every number right. Look at them undressed (`unreal_layer_body.png`): clothes hid it. The chest was tried and is pinched: it stays Epic's.
- `clothes cover the skin` comes to its limit in `sit` with a tee tucked into a skirt on a very narrow waist: its cut edge comes through the waistband. A higher or a closer edge was tried and is worse. The knit passes.
- They look twenty years older than the picture: `wrinkles` and `marks` choose a whole scanned skin. Start from 0.

**The open route in Unreal (`unreal/open_build.py`)**
- A head with corners, torn cloth and sky through the eye, although the mesh is fine: a coarse level was drawn. `LODSyncComponent` keeps all layers at one level, and pictures force the finest through it. Look for this before you blame the mesh.
- Hair that hangs in the air where the head stood at rest: it is bound to a level of the body that is not drawn. Light people get a coarser first level, never `min_lod`.
- Hair follows skin only with `r.SkinCache.CompileShaders`. `init --project-settings` adds it.
- Hair in dots from a metre away: `use_stable_rasterization`.
- Swinging hair that looks right in a film can still fly apart in a game: the solver behaves differently at 30, 60 and 120 pictures a second, and when the person goes through the world and does not run on the spot. Try a change to `swing.py` in all of these, and after a jump. Damping of the bend without damping of the stretch explodes.
- Brown hair comes out black with the melanin that looks right in Blender (`tones`), and cards come out blond with the colour that looks right on strands (`locks`).
- Fine lines across the skin: Unreal's own `DefaultNormal` picture has tiles in it. Draw a flat one.
- Grainy skin: Burley's way of spreading light. Grain round the eyes: brows that throw a shadow.
- A hard white dot in every pupil, like a doll's: no light at all but a hole. The kit's iris is a ring, and one saw through it and out of the head (`close_pupils` in `ict.py`). Take all gloss off: what still shines is a hole.
- Skin like cobblestones on the chest: pores that follow a sheet are as large as it is drawn out there. They are measured in centimetres now.
- Arms greyer than the face: the body took its tone from the jaw, which has beard and shade in it.
- Eyes that stare or glow: light spread from the white into the iris. The eye itself gets hardly any depth or gloss, the cornea has the gloss.
- A mesh took a minute more to import: every property set on it builds it anew, unless it is set with `PropertyAccessChangeNotifyMode.NEVER`; levels come from one `SkeletalMeshLODSettings`.
- Python can write a blueprint's graph from Unreal 5.9 on only. Without it nothing makes a second mesh follow the first, so older ones get body and clothes in one (`<who>_whole.fbx`).

## Working

- Look at every side, posed and standing, before you show anyone. Faults at the back and in profile were missed longest, because the front looked good.
- A measurement that disagrees with your eyes is a reason to look again, not a verdict. A clean count has been a broken check more than once.
- Check a reviewer's claim, its direction too, against the picture. "Too narrow" has turned out too wide.
- One score is noise: the same person was given 7.4 and 8.6 in different rounds. Faults that several reviewers name unasked are the signal.
- A fault the user had to point out belongs in `check` if a machine can find it. Put the fault into a copy (`tests/faults.py` in the kit's repo) to prove that it does.
- After two misses from a description in words, trace or measure the reference instead.
