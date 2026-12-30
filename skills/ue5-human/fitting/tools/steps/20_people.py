# each of the subjects: remaining faces solved; her body laid on her sheet; head joined; face back on. Each step is left out when its result is there already
import json

ASSET = table("asset")


def dump(path):
    array.array("f", [x for p in verts() for x in (p.x, p.y, p.z)]).tofile(open(path, "wb"))


def wearface(n):
    S.set_face_model_coefficients(c, json.load(open(f"{H}/face_{n}.json")))
    S.commit_face_state(c)


def steps():
    for w in [subject]:
        n = w.lower()
        edit(ASSET[w])
        tryit("unrig", lambda: S.remove_face_rig(c))
        bald()
        yield 3
        respawn()
        yield 6
        if not os.path.exists(f"{H}/face_{n}.json"):
            yield from liken(w, 6)
        if not os.path.exists(f"{H}/{n}_base.bin"):
            dump(f"{H}/{n}_base.bin")
        yield from offline("bodyfit.py", w)
        shape(f"{H}/{n}_shape.bin")
        yield 1
        S.commit_body_state(c)
        fit_head()
        wearface(n)
        S.assemble_for_preview(character=c)
        yield 3
        respawn()
        yield 6
        dump(f"{H}/{n}_whole.bin")
        LIB.save_loaded_asset(c)
        say(
            "STANDING",
            w,
            "off the wanted shape by",
            round(
                max(
                    abs(p - q)
                    for p, q in zip(
                        *[
                            array.array("f", open(f"{H}/{n}_{k}.bin", "rb").read())[24049 * 3 :]
                            for k in ("shape", "whole")
                        ]
                    )
                ),
                2,
            ),
        )
        yield from pictures("body_" + n, "body")
        U.SystemLibrary.execute_console_command(None, "TRANSACTION RESET")
        U.SystemLibrary.collect_garbage()
        yield 1
