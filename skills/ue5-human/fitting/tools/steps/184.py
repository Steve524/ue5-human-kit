"""Export matching raw, reshaped and posed meshes for garment fitting."""
import shutil
from pathlib import Path

for module in ("wig", "final"):
    exec(open(R + "/" + module + ".py", encoding="utf8").read(), globals())


def steps():
    w = subject
    shape_dir = Path(H) / "shape"
    (shape_dir / f"{w}_arm.json").unlink(missing_ok=True)
    (Path(H) / "cloth" / f"{w}_under.txt").touch()
    full = bare(w, "_full", f"{H}/ward/none.txt")
    neck_and_face(w)
    for tag in ("raw", "mould", "posed"):
        raw = tag == "raw"
        body = U.load_asset(mh(w, "Body")) if raw else full
        yield from cast(w, "", (), body, tag == "posed", raw=raw)
        dump_shape(w)
        for part in ("body", "face"):
            for path in shape_dir.glob(f"{w}_{part}_*.bin"):
                shutil.copyfile(path, Path(H) / "ward" / f"{tag}_{path.name}")
    yield from one_by_one(bodies(w, "baldb"))
    yield from one_by_one(portraits(w, "bald"))
    yield from one_by_one(portraits(w))
