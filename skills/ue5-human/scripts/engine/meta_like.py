"""Makes a MetaHuman look like pictures. unreal/meta_build.py calls it while the character is open, and gives Epic's own tools what comes back.

blender -b --factory-startup -P meta_like.py -- face <packed head of ICT-FaceKit> <pictures.json> <Epic's head, .fbx> <to.fbx> <to_likeness.json>
    the pictures shape the kit's head (likeness.py), and Epic's head is drawn to the places its points have there. Its points stay the same ones, by which Epic knows them again.
blender -b --factory-startup -P meta_like.py -- body <pictures.json> <the whole bare body, .fbx> <to.json>
    how much wider each girth has to be, 1 as it is, by Epic's names for them
blender -b --factory-startup -P meta_like.py -- outline <pictures.json> <the whole bare body, .fbx> <its points as Epic counts them, .bin> <to.bin>
    what Epic's measures cannot reach, such as a waist as narrow as a drawn one: the points themselves moved to the outline. Writes nothing if there is little to do

epic_places.npz says where on the picture of Epic's skin (uv) the finder's points lie, how sure each is, and how far the kit's head has them elsewhere: tests/epic_places.py measures that.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure
import likeness

SURE = 150    # points told less well than this (1 / metres) are left alone
FADE = .09    # metres from the face where the head is as it was
GIRTH = dict(bust="Chest", waist="Waist", hips="Hip", thigh="Thigh", calf="Calf")    # figure.py's names and Epic's
# Epic's skin in linear light, read off its face textures (cheeks, forehead, chin; two presets): tone 0 to 1 down, red 0, .5 and 1 across.
SKIN = np.array((((.728, .349, .24), (.688, .35, .268), (.649, .353, .298)),
                 ((.505, .207, .115), (.465, .209, .138), (.426, .211, .163)),
                 ((.303, .107, .047), (.274, .107, .06), (.247, .108, .075)),
                 ((.145, .043, .015), (.128, .043, .021), (.114, .043, .028)),
                 ((.044, .01, .003), (.038, .01, .004), (.032, .01, .007))))
RED = (.3, .85)
PLAIN, STRANGE = .6, .2    # an ordinary red; and how far from all of Epic's skins a colour is no skin's, but a painter's
ARM = ("clavicle", "upperarm", "lowerarm", "hand", "wrist", "thumb", "index", "middle", "ring", "pinky")
LITTLE = .004    # metres: a body that near to its pictures is left as Epic made it
MOST = 1.18    # so much wider or narrower in one turn


def laid(a, b, much):
    """What lays the points a on b, larger or smaller too: x -> x @ turn * size + shift."""
    m = much / much.sum()
    ma, mb = m @ a, m @ b
    U, s, Vt = np.linalg.svd((a - ma).T @ ((b - mb) * m[:, None]))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    turn, size = U @ D @ Vt, (s * np.diag(D)).sum() / (m @ ((a - ma) ** 2).sum(1))
    return turn, float(size), mb - ma @ turn * size


def spots(uv, tri, places):
    """The triangles and shares for places on the skin's picture. uv: triangles x 3 x 2."""
    a, b, c = uv.transpose(1, 0, 2).astype(float)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    area = np.where(np.abs(area) < 1e-14, np.inf, area)
    which, share = np.zeros((len(places), 3), int), np.zeros((len(places), 3))
    for i, (x, y) in enumerate(places):
        u = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / area
        v = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / area
        s = np.stack([u, v, 1 - u - v], 1)
        k = int(np.argmax(s.min(1)))    # inside it, or nearest to being so
        which[i], share[i] = tri[k], np.clip(s[k], 0, 1) / np.clip(s[k], 0, 1).sum()
    return which, share


def drawn(p, here, goal, sure, wide=.016, stiff=.035):
    """The points p after those at `here` went to `goal`: what the whole face does, less and less away from it, and then what each place does."""
    here, move, sure = here[sure > SURE], (goal - here)[sure > SURE], sure[sure > SURE]
    near = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / (2 * wide ** 2))
    one = lambda a: np.c_[np.ones(len(a)), a]
    whole = np.linalg.lstsq(one(here) * sure[:, None], move * sure[:, None], rcond=None)[0]
    own = np.linalg.solve(near(here, here) + np.diag(stiff * (sure.max() / sure) ** 2), move - one(here) @ whole)
    out = p.copy()
    for part in np.array_split(np.arange(len(p)), max(1, len(p) // 4000)):
        q = p[part]
        far = np.sqrt(((q[:, None] - here[None]) ** 2).sum(2).min(1))
        k = np.clip(1 - far / FADE, 0, 1)[:, None]
        out[part] += one(q) @ whole * (k * k * (3 - 2 * k)) + near(q, here) @ own
    return out


def aimed(kit, skin, pics, at):
    """Where the pictures want the points of Epic's face, which now lie `at`; how sure each is; and the front picture's camera in that space."""
    with np.load(os.path.join(HERE, "epic_places.npz")) as k:
        left, off = k["left"].astype(float), k["off"].astype(float)
    fit = likeness.Fit(kit, skin).solve(pics)
    shape = fit.V + np.tensordot(fit.w, fit.I, 1)
    shape = shape[:skin] + fit.rest(pics)
    t = fit.table
    tri, share = t["tri"][0], t["share"][0].astype(float)
    found, plain = fit.at(tri, share, shape), fit.at(tri, share, fit.V)
    sure = 1 / (np.hypot(t["left"][0], left) + .0005)
    much = np.where(sure > SURE, sure, 0) ** 2
    turn, size, _ = laid(found, plain, much)
    found = found + off @ turn.T / size    # off is told on the plain head
    turn, size, shift = laid(found, at, much)
    view = fit.views[0]
    camera = dict(R=(view.R @ turn).tolist(), scale=view.scale / size, at=view.at.tolist(), far=view.far * size, middle=shift.tolist(), size=list(pics[0]["size"]))
    return found @ turn * size + shift, sure, camera


def skin_of(seen):
    """The person file's tone and red for skin that has this colour in a picture (linear light). Within about .1 on six MetaHumans in Unreal's daylight, once made .1 darker."""
    want = np.log(likeness.painted(np.asarray(seen, float))) - .1
    u, v = np.meshgrid(np.linspace(0, 1, 101), np.linspace(*RED, 56), indexing="ij")
    i, j = np.minimum((u * 4).astype(int), 3), np.minimum((v * 2).astype(int), 1)
    f, g, a = (u * 4 - i)[..., None], (v * 2 - j)[..., None], np.log(SKIN)
    here = (a[i, j] * (1 - f) + a[i + 1, j] * f) * (1 - g) + (a[i, j + 1] * (1 - f) + a[i + 1, j + 1] * f) * g
    far = np.sqrt((((here - want) * (1, 1, .6)) ** 2).sum(2))
    if far.min() > STRANGE:    # drawn skin is pinker than any is, and was taken for a tan: its red light alone tells how pale it is
        far = abs(here[..., 0] - want[0]) + 9 * abs(v - PLAIN)
    k = np.unravel_index(far.argmin(), u.shape)
    return dict(tone=round(float(u[k]), 2), red=round(float(v[k]), 2))


def wider(wanted, now):
    """How much each girth has to grow, from the widths in the picture and here."""
    out = {}
    for ours, epics in GIRTH.items():
        k = [wanted[n] / now[n] for n in (ours, ours + "_deep") if n in wanted and np.isfinite(wanted[n]) and np.isfinite(now.get(n, np.nan))]
        if k:
            out[epics] = float(np.clip(np.mean(k), 1 / MOST, MOST))
    return out


def brought(path):
    """The finest mesh of an Unreal export, in metres, and where its head bone rests."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path)
    bpy.context.view_layer.update()
    o = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    m = np.array(o.matrix_world)
    p = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
    bone = np.array(rig.matrix_world @ rig.data.bones["head"].head_local) if "head" in rig.data.bones else np.zeros(3)
    k = .01 if np.ptp(p, 0).max() > 10 else 1
    return o, p * k, bone * k


def face(head, pictures, epics, to, camera_to):
    import bpy
    import ict
    from mesh import corners, triangles
    with open(pictures, encoding="utf-8") as f:
        read = json.load(f)
    pics = [read[k] for k in ("front", "three", "side") if k in read]
    o, p, bone = brought(epics)
    tri, corner = triangles(o)
    slot = np.empty(len(o.data.loop_triangles), np.int32)
    o.data.loop_triangles.foreach_get("material_index", slot)
    skin = slot == next(i for i, m in enumerate(o.data.materials) if m.name.startswith("head_shader"))
    tri, uv = tri[skin], corners(o, 0)[corner[skin]]
    with np.load(os.path.join(HERE, "epic_places.npz")) as k:
        which, share = spots(uv, tri, k["uv"])
    at = np.einsum("ijk,ij->ik", p[which], share)
    try:
        goal, sure, camera = aimed(ict.load(head), ict.SKIN, pics, at)
    except ValueError as e:
        raise SystemExit(f"STOP: {e}")
    used, back = np.unique(tri, return_inverse=True)
    q = drawn(p[used], at, goal, sure)
    print("LIKE", f"the face goes {np.linalg.norm(goal - at, axis=1)[sure > SURE].mean() * 1000:.1f} mm on average, at most {np.linalg.norm(q - p[used], axis=1).max() * 1000:.1f}")
    with open(camera_to, "w", encoding="utf-8") as f:
        skin = skin_of(read["front"]["skin"])
        json.dump(dict(camera, bone=bone.tolist(), skin=skin), f)
    print("LIKE the picture's skin is", ", ".join(f"{k} {v}" for k, v in skin.items()))
    me = bpy.data.meshes.new("head")
    me.from_pydata((q * 100).tolist(), [], back.reshape(-1, 3).tolist())
    me.uv_layers.new(name="DiffuseUV").data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.shade_smooth()
    new = bpy.data.objects.new("head", me)
    bpy.context.scene.collection.objects.link(new)
    bpy.ops.object.select_all(action="DESELECT")
    new.select_set(True)
    bpy.context.view_layer.objects.active = new
    bpy.context.scene.unit_settings.scale_length = .01
    bpy.ops.export_scene.fbx(filepath=to, use_selection=True, object_types={"MESH"}, mesh_smooth_type="FACE", bake_anim=False)


def body(pictures, epics, to):
    from mesh import triangles
    with open(pictures, encoding="utf-8") as f:
        read = json.load(f)
    wanted = figure.measures(read["body"]["rows"], read.get("body_side", {}).get("rows"))
    if wanted is None or np.isnan([wanted[k] for k in ("waist", "hips")]).all():
        raise SystemExit("STOP: the body picture does not show legs apart and arms held away from the trunk, so there is nothing to measure. Use one that does, or leave it out")
    o, p, _ = brought(epics)
    now = figure.measures(*(figure.rows(p, triangles(o)[0], side) for side in (False, True)))
    if now is None:
        raise SystemExit("STOP: this MetaHuman's body could not be measured")
    print("LIKE", "in hundredths of the height, in the picture and here:", ", ".join(f"{k} {wanted[k]:.1f} {now[k]:.1f}" for k in figure.KEYS if np.isfinite(wanted[k])))
    with open(to, "w", encoding="utf-8") as f:
        json.dump(wider(wanted, now), f)


def outline(pictures, epics, points, to):
    from mesh import triangles
    from wear import parting, pulls, tree
    with open(pictures, encoding="utf-8") as f:
        read = json.load(f)
    o, p, _ = brought(epics)
    w, names = pulls(o)
    arm = w[:, [n.startswith(ARM) and "toe" not in n for n in names]].sum(1)
    q = figure.reshaped(p, arm, triangles(o)[0], read["body"]["rows"], read.get("body_side", {}).get("rows"), parting(p, triangles(o)[0]))
    if q is None:
        return print("LIKE the outline of the body picture cannot be followed row by row: it stays as Epic's measures have it")
    moved = np.linalg.norm(q - p, axis=1)
    if moved.max() < LITTLE:
        return print("LIKE the body is as near to its picture as it gets")
    # Epic's own points are centimetres, y the other way round, some of them twice where two parts meet. Each goes as the one that lies there in the export.
    v = np.fromfile(points, np.float32).reshape(-1, 3).astype(float)
    here, near = v * (.01, -.01, .01), tree(p)
    found = [near.find(x)[1:] for x in here]
    step = (q - p)[[i for i, _ in found]]
    far = max(np.array([d for _, d in found])[np.linalg.norm(step, axis=1) > 1e-5], default=0)    # the head is another matter: Epic keeps it apart, and it does not move here
    if far > .002:
        raise SystemExit(f"STOP: Epic's points and the exported body do not lie together: {far * 1000:.0f} mm apart")
    here += step
    (here * (100, -100, 100)).astype(np.float32).tofile(to)
    now = figure.measures(*(figure.rows(q, triangles(o)[0], side) for side in (False, True)))
    print("LIKE", f"the outline moved by {moved.max() * 100:.1f} cm at most:", ", ".join(f"{k} {now[k]:.1f}" for k in figure.KEYS if now and np.isfinite(now[k])))


if __name__ == "__main__":
    do, *rest = sys.argv[sys.argv.index("--") + 1:]
    dict(face=face, body=body, outline=outline)[do](*rest)
