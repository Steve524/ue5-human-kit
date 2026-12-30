"""Hair that swings: the same numbers for both routes. open_build.py and meta_build.py import this.

Found by trying, on long hair, a bob and Epic's straight hair, running through the world at 30, 60 and 120 pictures a second, put somewhere else in a jump and hidden for a while.
What matters: much damping, of bend and stretch alike (of bend alone, the hair explodes; with little, strands fly up at 60 pictures a second); as stiff at the ends as at the roots,
or it hangs into the face; and hardly any of the way the person goes through the world, or it streams out like a flag.
"""
import unreal

LEVELS = 2    # nearest ones in which it swings: from further off nobody sees it, and it costs as much
GUIDES = .02    # of the strands of the open route's hair: these swing, the others go with them. Epic's hair brings its own


def curve(value):
    c = unreal.RuntimeFloatCurve()
    c.import_text(f"(EditorCurveData=(Keys=((Time=0,Value={value}),(Time=1,Value={value}))))")
    return c


def put(thing, **values):
    for k, v in values.items():
        thing.set_editor_property(k, v)
    return thing


def groom(asset, swings, own_guides=True, off=.1):
    """How a groom moves: by itself if swings, else only with the skin it grows from. off: centimetres it is kept from the shapes that stand for the body; less than 0 makes them smaller."""
    override, groups = unreal.GroomOverrideType, []
    for g in asset.get_editor_property("hair_groups_physics"):
        put(g, solver_settings=put(g.get_editor_property("solver_settings"), enable_simulation=swings))
        if swings:
            m = g.get_editor_property("material_constraints")
            put(m, bend_constraint=put(m.get_editor_property("bend_constraint"), bend_damping=.3, bend_stiffness=.1, bend_scale=curve(1)), stretch_constraint=put(m.get_editor_property("stretch_constraint"), stretch_damping=.3, stretch_stiffness=1.),
                collision_constraint=put(m.get_editor_property("collision_constraint"), collision_radius=off, radius_scale=curve(1), static_friction=.1, kinetic_friction=.1))
            put(g, material_constraints=m, solver_settings=put(g.get_editor_property("solver_settings"), niagara_solver=unreal.GroomNiagaraSolvers.ANGULAR_SPRINGS, sub_steps=10, iteration_count=10, gravity_preloading=0.),
                external_forces=put(g.get_editor_property("external_forces"), air_drag=1., gravity_vector=unreal.Vector(0, 0, -981)),
                strands_parameters=put(g.get_editor_property("strands_parameters"), strands_size=unreal.GroomStrandsSize.SIZE8, strands_smoothing=0.))
        groups.append(g)
    asset.set_editor_property("hair_groups_physics", groups)
    if not swings:
        return
    if not own_guides:
        asset.set_editor_property("hair_groups_interpolation", [put(g, interpolation_settings=put(g.get_editor_property("interpolation_settings"), guide_type=unreal.GroomGuideType.GENERATED, hair_to_guide_density=GUIDES)) for g in asset.get_editor_property("hair_groups_interpolation")])
    levels = []
    for h in asset.get_editor_property("hair_groups_lod"):
        levels.append(put(h, lo_ds=[put(l, simulation=override.ENABLE if i < LEVELS else override.DISABLE) for i, l in enumerate(h.get_editor_property("lo_ds"))]))
    asset.set_editor_property("hair_groups_lod", levels)


def settings(was=None):
    """For the part of the blueprint that shows the hair. It begins anew when the person is put more than half a metre away between two pictures: Unreal looks for that
    only while the two scales are not both 0. Where it names no shapes to fall on, Unreal takes those of the mesh it hangs on."""
    s = was or unreal.HairSimulationSettings()
    return put(s, simulation_setup=put(s.get_editor_property("simulation_setup"), local_simulation=True, local_bone="root", linear_velocity_scale=.1, angular_velocity_scale=.1, teleport_distance=50.))
