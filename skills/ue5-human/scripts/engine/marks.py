"""Draws a source head so that its marks can be read, and shows what the person file makes of it. In seconds: no build.
A head with eyeballs of its own needs no marks: then it only says so.

blender -b -P marks.py -- <assets folder> <out folder> <person file>
marks_front.jpg and marks_left.jpg: 0.4 mm to a pixel, with a line every 100 pixels and the file's eyes in green.
marks_hair.jpg: front, left and back, hair in red and waste in blue. Prints how bright and how saturated the face and the crown are.
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import person
import sources
from mesh import point_colour
from paint import load, save_jpg

ASSETS, OUT, FILE = sys.argv[sys.argv.index("--") + 1:]
WAYS = dict(front=(0, -1, 0), left=(1, 0, 0), back=(0, 1, 0))
WIDE = 1000


def shoot(o, colours, way):
    """A flat picture of the head from one side, (1000, 1000, 3), row 0 at the bottom."""
    s = bpy.context.scene
    s.display.shading.color_type = "TEXTURE" if colours is None else "VERTEX"
    if colours is not None:
        a = o.data.color_attributes.get("tell") or o.data.color_attributes.new("tell", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.concatenate([colours, np.ones((len(colours), 1))], 1).astype(np.float32).ravel())
        o.data.color_attributes.active_color = a
    cam = s.camera
    cam.location = Vector((0, 0, 1.62)) + Vector(WAYS[way]) * 2
    cam.rotation_euler = (-Vector(WAYS[way])).to_track_quat("-Z", "Y").to_euler()
    s.render.filepath = os.path.join(OUT, "marks_tmp.png")
    bpy.ops.render.render(write_still=True)
    a = load(s.render.filepath)[..., :3]
    os.remove(s.render.filepath)
    return a


def line(a, p, q, colour, thick=1):
    """In the marks' own pixels, whose y runs down."""
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]), 1)) * 2
    x, y = np.linspace(p[0], q[0], n).astype(int), WIDE - 1 - np.linspace(p[1], q[1], n).astype(int)
    for dx in range(-thick, thick + 1):
        for dy in range(-thick, thick + 1):
            a[np.clip(y + dy, 0, WIDE - 1), np.clip(x + dx, 0, WIDE - 1)] = colour


def grid(a):
    for k in range(100, WIDE, 100):
        a[:, k] = a[:, k] * .6 + .4 * (1. if k == 500 else .7)
        a[WIDE - 1 - k] = a[WIDE - 1 - k] * .6 + .4 * (1. if k == 500 else .7)
        for j in range(k // 100):    # as many ticks at the edge as hundreds
            line(a, (k + 6 + j * 6, 4), (k + 6 + j * 6, 16), (1, 1, 1), 0)
            line(a, (4, k + 6 + j * 6), (16, k + 6 + j * 6), (1, 1, 1), 0)


def main():
    _, spec = person.load(FILE)
    marks, folder = spec["marks"], os.path.join(ASSETS, "sources", spec["source"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if marks is None:
        bpy.ops.import_scene.gltf(filepath=os.path.join(folder, "scene.gltf"))
        bpy.context.view_layer.update()
        found = [o for o in bpy.data.objects if o.type == "MESH"]
        for o in found:
            o.data.transform(o.matrix_world)
        if sources.own_eyes(found) is not None:
            print("MARKS none needed: this head has eyes of its own")
            return
        print("MARKS needed: its eyes are painted on. Give the file marks = dict(turn=(0, 0, 0), eyes=((420, 380), (580, 380))), read off the pictures")
        marks = dict(turn=(0, 0, 0), eyes=((420, 380), (580, 380)))
        bpy.ops.wm.read_factory_settings(use_empty=True)
    o = sources.load(folder, marks["turn"])
    s = bpy.context.scene
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    s.collection.objects.link(cam)
    s.camera, cam.data.type, cam.data.ortho_scale = cam, "ORTHO", WIDE * sources.STEP
    s.render.engine = "BLENDER_WORKBENCH"
    s.display.shading.light, s.display.shading.show_specular_highlight = "STUDIO", False
    s.render.resolution_x = s.render.resolution_y = WIDE
    s.view_settings.view_transform = "Standard"
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    t = m.node_tree.nodes.new("ShaderNodeTexImage")
    d = os.path.join(folder, "textures")
    t.image = bpy.data.images.load(os.path.join(d, next(f for f in os.listdir(d) if "baseColor" in f)))
    m.node_tree.nodes.active = t
    o.data.materials.clear()
    o.data.materials.append(m)
    o.data.polygons.foreach_set("material_index", np.zeros(len(o.data.polygons), np.int32))
    plain = {}
    for way, spots in (("front", marks["eyes"]), ("left", ())):
        a = plain[way] = shoot(o, None, way)
        a = a.copy()
        grid(a)
        for x, y in spots:
            for dx, dy in ((12, 0), (0, 12)):
                line(a, (x - dx, y - dy), (x + dx, y + dy), (.1, 1, .2))
        save_jpg(os.path.join(OUT, f"marks_{way}.jpg"), a)
    try:
        src, S, hairy, waste = sources.marked(folder, marks, spec["face"]["apart"])    # a second copy: its points keep their places, S is where they go
    except SystemExit as why:    # a face still turned away: that is what these pictures are for
        print(f"MARKS {str(why.code).replace("STOP: ", "")}. Set turn first, then eyes. No marks_hair.jpg until then")
        if os.path.exists(os.path.join(OUT, "marks_hair.jpg")):
            os.remove(os.path.join(OUT, "marks_hair.jpg"))
        return
    o.hide_render = True
    (ax, ay), (bx, by) = marks["eyes"]
    if abs(slope := math.degrees(math.atan2(by - ay, bx - ax))) > 1.5:
        print(f"MARKS the eyes slope: add {-slope:+.0f} to roll, the third number of turn, then read the marks again")
    colour = point_colour(src, d)
    tell = colour * .8 + .1
    tell[hairy] = tell[hairy] * .35 + np.array((.65, .05, .05))
    tell[waste] = tell[waste] * .35 + np.array((.05, .10, .65))
    save_jpg(os.path.join(OUT, "marks_hair.jpg"), np.concatenate([shoot(src, tell, w) for w in WAYS], 1))
    top, sat = colour.max(1), (colour.max(1) - colour.min(1)) / np.maximum(colour.max(1), .01)
    X, Y, Z = S.T
    where = dict(cheeks=(np.abs(np.abs(X) - .042) < .014) & (np.abs(Z - person.EYES[2] + .035) < .018) & (Y < -.05), forehead=(np.abs(X) < .03) & (np.abs(Z - person.EYES[2] - .045) < .010) & (Y < -.07),
                 crown=Z > person.EYES[2] + .095, back=(Y > .05) & (Z > person.EYES[2] - .03), throat=(np.abs(X) < .03) & (np.abs(Z - person.EYES[2] + .125) < .012) & (Y < -.02))
    for n, k in where.items():
        if k.sum() > 20:
            share = hairy[k].mean()
            if n in ("crown", "back") and .03 < share < .97 or n == "cheeks" and share > .05:
                print(f"MARKS look at the {n} in marks_hair.jpg: {share:.0%} of it counts as hair")
            print(f"MARKS {n}: c {np.percentile(top[k], (5, 50, 95)).round(2).tolist()} sat {np.percentile(sat[k], (5, 50, 95)).round(2).tolist()} (5, 50 and 95 of a hundred), hair {share:.0%}, waste {waste[k].mean():.0%}")


main()
