"""Draws a finished person for the reviewer: always the same views in the same light, so that two builds can be laid side by side.

blender -b -P pictures.py -- <out folder> <person file>
look_head.jpg: front, both three-quarters, both profiles, back, hairline, ear, collar, from above. look_body.jpg: standing, walking, sitting, reaching, hands, feet.
The materials stand in for the ones unreal/import_person.py makes.
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import person
import poses
from mesh import gpu
from paint import DEEP, WIDE, load, save_jpg

SIZE = (620, 760)
# pose: {view: (from, to, lens)}, in metres; those of the head go along with it.
HEAD = {"stand": dict(front=((0, -1.0, 1.64), (0, 0, 1.63), 78), left34=((.62, -.78, 1.64), (0, 0, 1.63), 78), right34=((-.62, -.78, 1.64), (0, 0, 1.63), 78), left=((1.0, .02, 1.64), (0, .02, 1.63), 78),
                      right=((-1.0, .02, 1.64), (0, .02, 1.63), 78), back=((.12, 1.0, 1.68), (0, .02, 1.62), 74), hairline=((.10, -.62, 1.80), (0, -.06, 1.70), 100), ear=((.62, -.20, 1.67), (.06, .0, 1.645), 130),
                      collar=((.28, -.80, 1.58), (0, 0, 1.49), 90), above=((-.30, -.55, 2.10), (0, 0, 1.70), 72))}
BODY = {"stand": dict(front=((0, -3.1, 1.05), (0, 0, .92), 56), side=((3.1, -.1, 1.05), (0, 0, .92), 56), back=((-.9, 2.95, 1.25), (0, 0, .92), 56), hand=((.95, -.95, .95), (.27, -.05, .86), 85), feet=((.65, -1.2, .50), (0, -.03, .10), 72)),
        "walk": dict(walk=((1.3, -2.8, 1.1), (0, 0, .92), 56), walk_back=((-1.6, 2.6, 1.2), (0, 0, .92), 56)), "sit": dict(sit=((1.7, -2.3, 1.2), (0, -.15, .95), 58)),
        "reach": dict(reach=((.5, -3.0, 1.3), (0, 0, 1.15), 50)), "look": dict(look=((.25, -1.05, 1.62), (0, 0, 1.55), 66))}


class Nodes:
    def __init__(s, m):
        m.use_nodes = True
        s.t = m.node_tree
        s.t.nodes.clear()
        out, s.b = s.t.nodes.new("ShaderNodeOutputMaterial"), s.t.nodes.new("ShaderNodeBsdfPrincipled")
        s.t.links.new(s.b.outputs[0], out.inputs[0])

    def n(s, kind, *inputs, **k):
        x = s.t.nodes.new("ShaderNode" + kind)
        for a, b in k.items():
            setattr(x, a, b)
        for i, v in enumerate(inputs):
            s.set(x.inputs[i], v)
        return x

    def set(s, to, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, to)
        else:
            to.default_value = v

    def image(s, path, colour=True, uv=None):
        x = s.n("TexImage", *([uv] if uv else []))
        x.image = bpy.data.images.load(path, check_existing=True)
        x.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        return x.outputs[0]

    def math(s, a, b, how="MULTIPLY"):
        return s.n("Math", a, b, operation=how).outputs[0]

    def mix(s, a, b, f=1., how="MULTIPLY"):
        x = s.n("Mix", data_type="RGBA", blend_type=how)
        for i, v in ((0, f), (6, a), (7, b)):
            s.set(x.inputs[i], (*v, 1) if isinstance(v, tuple) else v)
        return x.outputs[2]

    def split(s, colour):
        return s.n("SeparateColor", colour).outputs

    def bumps(s, colour):
        s.set(s.b.inputs["Normal"], s.n("NormalMap", 1., colour).outputs[0])


def material(m, who, spec, out):
    slot, g = m.name.split(".")[0], Nodes(m)
    b, f = g.b.inputs, os.path.join(out, f"{who}_{slot}_")
    parts = g.split(g.n("VertexColor", layer_name="Parts").outputs[0])
    if slot == "shoes":
        g.set(b["Base Color"], g.image(f + "colour.png"))
        if os.path.exists(f + "normal.png"):
            g.bumps(g.image(f + "normal.png", False))
        b["Roughness"].default_value = .6
        return
    masks = g.split(g.image(f + "masks.png", False))
    g.set(b["Roughness"], masks[0])
    if slot in ("skin", "head"):
        colour = g.image(f + "colour.png")
        g.set(b["Base Color"], g.mix(colour, tuple(spec["dark"] * k for k in (1, .97, .94))) if slot == "skin" else colour)
        g.set(b["Subsurface Weight"], g.math(masks[1], .16))
        b["Subsurface Radius"].default_value, b["Subsurface Scale"].default_value, b["Specular IOR Level"].default_value = (1, .3, .15), .006, .4
        g.bumps(g.image(f + "normal.png", False))
        g.set(b["Alpha"], g.math(1., g.math(parts[0], .97, "GREATER_THAN"), "SUBTRACT"))    # skin that clothes cover is cut
        return
    c, sheets, uv = g.image(f + "colour.png"), json.load(open(os.path.join(out, who + "_body.json"))), g.n("UVMap").outputs[0]
    normal = g.image(f + "normal.png", False)
    for part, on in (("shirt", g.math(1., parts[1], "SUBTRACT")), ("trousers", parts[1])):    # the weave on top of the folds, on its own garment
        kind, (across, up) = sheets[part]["weave"], sheets[part]["metres"]
        weave = g.image(os.path.join(out, f"weave_{kind}_normal.png"), False, g.n("VectorMath", uv, (across / WIDE[kind], up / WIDE[kind], 1), operation="MULTIPLY").outputs[0])
        add = g.n("VectorMath", g.n("VectorMath", weave, (.5, .5, 1), operation="SUBTRACT").outputs[0], operation="SCALE")
        g.set(add.inputs["Scale"], g.math(on, DEEP[kind]))
        normal = g.n("VectorMath", normal, add.outputs[0], operation="ADD").outputs[0]
    g.bumps(normal)
    dye = g.mix(spec["shirt_colour"], spec["trousers_colour"], parts[1], "MIX")
    fuzz = g.math(g.math(g.n("LayerWeight", .35).outputs[1], .9), 1., "ADD")
    g.set(b["Base Color"], g.mix(g.mix(g.mix(c, dye), g.math(masks[1], 6.)), fuzz))
    b["Specular IOR Level"].default_value = .25


def stage(scene):
    gpu(scene, 64)
    scene.cycles.use_denoising = True
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    w = scene.world = bpy.data.worlds.new("sky")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value, w.node_tree.nodes["Background"].inputs[1].default_value = (.55, .62, .78, 1), .75
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.color, sun.data.energy, sun.data.angle, sun.rotation_euler = (1, .94, .85), 3.2, .05, (.75, .05, .60)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.clip_start = .05
    for o in (sun, cam):
        scene.collection.objects.link(o)
    scene.camera = cam
    return cam


def main():
    out, path = sys.argv[sys.argv.index("--") + 1:]
    who, spec = person.load(path)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(out, who + ".blend"))
    scene, o, rig = bpy.context.scene, bpy.data.objects[who], bpy.data.objects["root"]
    for m in o.data.materials:
        material(m, who, spec, out)
    cam, tmp = stage(scene), os.path.join(out, "look_tmp.png")
    o.hide_render = True
    for sheet, jobs, across in (("head", HEAD, 5), ("body", BODY, 5)):
        pics = []
        for pose, views in jobs.items():
            me, head = poses.posed(o, rig, pose)
            stand_in = bpy.data.objects.new("posed", me)
            scene.collection.objects.link(stand_in)
            for name, (at, to, lens) in views.items():
                go = head if sheet == "head" or name == "look" else Matrix()
                at, to = go @ Vector(at), go @ Vector(to)
                cam.location, cam.data.lens, cam.rotation_euler = at, lens, (to - at).to_track_quat("-Z", "Y").to_euler()
                scene.render.filepath = tmp
                bpy.ops.render.render(write_still=True)
                pics.append(load(tmp)[..., :3])
            bpy.data.objects.remove(stand_in)
        while len(pics) % across:
            pics.append(np.zeros_like(pics[0]))
        rows = [np.concatenate(pics[i:i + across], 1) for i in range(0, len(pics), across)]
        save_jpg(os.path.join(out, f"look_{sheet}.jpg"), np.concatenate(rows[::-1], 0))
    os.remove(tmp)


main()
