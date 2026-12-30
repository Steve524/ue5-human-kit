for module in ("wig", "final", "moves"):
    exec(open(R + "/" + module + ".py", encoding="utf8").read(), globals())


def steps():
    nn = os.environ.get("FIT_OUTFIT", "01")
    style = os.environ.get("FIT_STYLE", "")
    if style:
        yield from groom_in(style)
    outfit_in(subject, nn)
    props_in(subject, nn)
    yield from dressed(subject, nn, style)
    yield from one_by_one(portraits(subject, wide=True))
    yield from moving(subject, nn, hair=style or None)
