"""What somebody's face does while a sound is heard: lips, jaw, blinks, brows and eyes, thirty times a second. The sums are Blood's: native/talk.blood.

Run by `human.py say`, which between the two lets Rhubarb Lip Sync hear which mouth is made when:
blender -b --factory-startup -P talk.py -- sound <their sound, any kind Blender reads> <to.wav>
blender -b --factory-startup -P talk.py -- face <that .wav> <Rhubarb's cues.json> <who> <to.json>
"""
import json
import os
import sys
import wave
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake

FPS, RATE = 30, 48000
MOVES = ("jaw", "funnel", "pucker", "stretch", "smile", "upper", "lower", "press", "roll_lower", "roll_upper", "blink", "brow_inner", "brow_outer", "eyes_left", "eyes_right", "eyes_down")    # talk.blood's order
MOUTHS = "ABCDEFGHX"
MOST = 300    # seconds: longer ones make an animation nobody can work with


def heard(path):
    """A sound as numbers from -1 to 1. It is one that sound() wrote."""
    with wave.open(path, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth()) == (1, 2), path
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()


def sound(given, to):
    import aud
    try:
        a = aud.Sound(given).rechannel(1).resample(RATE, True).data()[:, 0]
    except Exception as e:
        raise SystemExit(f"STOP: Blender cannot read {given} as sound: {e}")
    if len(a) < RATE * .2 or np.abs(a).max() < .01:
        raise SystemExit(f"STOP: there is nothing to hear in {given}")
    if len(a) > MOST * RATE:
        raise SystemExit(f"STOP: {given} lasts {len(a) / RATE:.0f} seconds. Cut it into pieces of at most {MOST}")
    with wave.open(to, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())


def face(a, rate, cues, seed):
    """(frames, MOVES), 0 to 1. cues: (second, letter), in order."""
    if not bake.LIB:
        raise SystemExit("STOP: speech is worked out by the kit's Blood library, which does not load on this computer: it needs Windows with AVX2, macOS 15 on an Apple processor, or Linux on x64")
    out = np.zeros((int(np.ceil(len(a) / rate * FPS)) + 1, len(MOVES)), np.float32)
    bake.call("bake_talk", bake.of(a), int(rate), bake.of([t for t, _ in cues], np.float64), bake.of([MOUTHS.index(m) for _, m in cues], np.int32), float(FPS), int(seed), out)
    return out


if __name__ == "__main__":
    do, *given = sys.argv[sys.argv.index("--") + 1:]
    if do == "sound":
        sound(*given)
    else:
        wav, cues, who, to = given
        with open(cues, encoding="utf-8") as f:
            said = [(c["start"], c["value"]) for c in json.load(f)["mouthCues"]]
        rows = face(*heard(wav), said, zlib.crc32((who + os.path.basename(to)).encode()) % 100003)
        with open(to, "w", encoding="utf-8") as f:
            json.dump(dict(fps=FPS, moves=MOVES, frames=[[round(float(x), 4) for x in r] for r in rows]), f)
        print(f"TALK {len(rows)} frames, {len(said)} mouths, jaw at most {rows[:, 0].max():.2f}")
