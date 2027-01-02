"""The shape of a head from pictures, by GNM, Google's model of heads: for `gnm` in a person's pictures, where it corrects what the kit finds by itself.

python gnm_shape.py OUT.npz FRONT [THREE] [SIDE]
Runs in a Python of its own with google-gnm, see README.md: nothing else in the kit needs one. About 9 GB of memory and 4 to 9 minutes; the models are fetched the first time.
OUT holds `skin`, where each of the 11,248 points of the kit's head lies on this one, in metres, turned as the camera saw it (face.py lays it on their own head), and `near`, which of them GNM's head has too: it has no throat.
gnm_places.npz says which place of GNM's head each of them is. Both heads number their points the same on everybody, so that was found once, on a head made with both.
"""
import os
import sys

import numpy as np
from PIL import Image

WIDE, TALL = 951, 1189    # of a picture, as GNM gets it


def framed(image, box):
    """The head in the middle of a picture of its own, with half its size round it."""
    x0, y0, x1, y1 = box
    half = max((x1 - x0) / WIDE, (y1 - y0) / TALL) * .8
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    out = image.transform((WIDE, TALL), Image.Transform.EXTENT, (x - half * WIDE, y - half * TALL, x + half * WIDE, y + half * TALL), Image.Resampling.BICUBIC, fillcolor=(128, 128, 128))
    return np.asarray(out)


def fitted(paths, far=8):
    """GNM's points for one person, as the front picture has them. far: how long the lens is, in widths of the picture. GNM itself takes a camera at arm's length, which bends the skull of a portrait to match."""
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection, first_order_fitter, forward, parameters
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box, gmr as gmr_step, image_io, intrinsics, landmark_weights, landmarks as landmark_step, pipeline, pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.prediction.predictors.detectors import iterative_detector
    from gnm.shape import gnm_jax, gnm_numpy
    which = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    finder = landmarks.LandmarkModel.from_remote(**which, preset=catalog.LandmarkModelPreset.VIT_LARGE)
    guess = gmr.GMRModel.from_remote(**which, preset=catalog.GMRModelPreset.VIT_LARGE, signature="inference_with_camera_to_image")
    head = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, **which)
    fast = gnm_jax.GNM.from_gnm(head)
    detector = iterative_detector.IterativeDetector(model=finder, max_prediction_steps=6)
    pictures = []
    for p in paths:
        image = Image.open(p).convert("RGB")
        found = detector.predict_from_image(np.asarray(image))
        if not found:
            raise SystemExit(f"STOP: GNM finds no head in {p}")
        pictures.append(framed(image, np.asarray(found[0].xyxy).tolist()))
    kind = scenario.Scenario.SINGLE_PERSON_IMAGE if len(pictures) == 1 else scenario.Scenario.SINGLE_PERSON_IMAGES
    builder = collection_builder.CollectionBuilder.from_scenario(kind, gnm_np=head, image_processor=image_io.ImageProcessor.from_images(pictures))
    seen = lambda parameters, collection: forward.landmark_fitting_forward(gnm_jnp=fast, parameters=parameters, collection=collection)
    solver = first_order_fitter.FirstOrderFitter(
        stages=presets.presets_for_scenario(kind), verbose=False, forward_fn=seen,
        losses=face_losses.build_face_loss(gnm_np=head, overrides={"identity_prior.weight": 1e-3, "expression_prior.weight": 5e-2}))
    steps = pipeline.ProcessorPipeline(processors=(
        builder.processors[0], box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=finder)), landmark_step.DenseLandmarksProcessor(model=finder, refinement_steps=1),
        *builder.processors[1:], landmark_weights.OutOfFrameWeightsProcessor(), intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=far), gmr_step.GMRProcessor(model=guess, gnm_np=head),
        pnp_initializer.GNMPnPInitializer(gnm_np=head), solver))
    shots, found = steps.process(collection.Collection(), parameters.FittingParameters())
    came = seen(found, shots)
    off = np.linalg.norm(np.asarray(came.landmarks_2d) - np.asarray(shots.landmarks.points), axis=-1).mean(-1).ravel()
    print("GNM: its points lie", [round(float(x), 1) for x in off], f"pixels from the pictures', of {TALL}")
    return np.asarray(came.vertices).reshape(len(paths), -1, 3)[0]


def on_the_kits(points):
    """The same places in the order of the kit's points."""
    with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gnm_places.npz")) as f:
        at, share, near = f["at"], f["share"].astype(float), f["near"]
    skin = (points[at] * share[..., None]).sum(1)
    return dict(skin=(skin - skin[near].mean(0)).astype(np.float32), near=near)


if __name__ == "__main__":
    if not 3 <= len(sys.argv) <= 5:
        raise SystemExit(__doc__)
    np.savez_compressed(sys.argv[1], **on_the_kits(fitted(sys.argv[2:])))
    print("wrote", sys.argv[1])
