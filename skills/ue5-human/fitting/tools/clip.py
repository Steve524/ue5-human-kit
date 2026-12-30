"""blender -b -P clip.py -- <out.fbx>: a black claw clip, 6.5 cm high, its middle at the origin, back of the head towards -y (Unreal cm)."""

import bpy, sys, math

bpy.ops.wm.read_factory_settings(use_empty=True)
made = []


def rod(pts, r):
    c = bpy.data.curves.new("r", "CURVE")
    c.dimensions = "3D"
    c.bevel_depth = 1
    c.bevel_resolution = 3
    s = c.splines.new("NURBS")
    s.points.add(len(pts) - 1)
    s.use_endpoint_u = True
    s.order_u = 3
    for p, q, w in zip(s.points, pts, r):
        p.co = (*q, 1)
        p.radius = w
    o = bpy.data.objects.new("r", c)
    bpy.context.scene.collection.objects.link(o)
    made.append(o)


for sg in (-1, 1):
    rod(
        [
            (sg * 0.55, -3.75, -2.9),
            (sg * 0.8, -4.2, -1.4),
            (sg * 0.75, -4.35, 0),
            (sg * 0.8, -4.2, 1.4),
            (sg * 0.55, -3.75, 2.9),
        ],
        [0.22, 0.34, 0.38, 0.34, 0.22],
    )  # the two halves, side by side down the back
    for z in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
        b = 2.7 - 0.14 * z * z
        rod(
            [
                (sg * 0.7, -4.15, z),
                (sg * (b * 0.75), -3.9, z * 1.08),
                (sg * b, -2.7, z * 1.12),
                (sg * (b * 0.95), -1.6, z * 1.1),
            ],
            [0.27, 0.25, 0.2, 0.08],
        )
    rod(
        [(sg * 0.5, -4.3, 0.2), (sg * 1.0, -5.0, 0.7), (sg * 1.2, -5.4, 1.4)], [0.3, 0.34, 0.26]
    )  # finger grips
for o in made:
    o.select_set(True)
bpy.context.view_layer.objects.active = made[0]
bpy.ops.object.convert(target="MESH")
bpy.ops.object.join()
o = bpy.context.object
o.name = "clip"
o.scale = (0.01, 0.01, 0.01)
bpy.ops.object.transform_apply(scale=True)
o.data.transform(__import__("mathutils").Matrix.Scale(-1, 4, (0, 1, 0)))
o.data.flip_normals()  # the importer mirrors y
bpy.ops.export_scene.fbx(
    filepath=sys.argv[sys.argv.index("--") + 1], use_selection=True, mesh_smooth_type="FACE"
)
print("clip", len(o.data.vertices))
