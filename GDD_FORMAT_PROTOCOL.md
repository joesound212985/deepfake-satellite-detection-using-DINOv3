# GDD-trained model: is the file format a cue? Protocol

Written 2026-11-29 before any number of this check was computed (Joe, 2026-11-29: "ok" to the proposal "test the
file-format cue in the GDD result"). The GDD-trained models (`gdd_s42-44`, GDD_TRAIN_PROTOCOL.md) reach an AUC near 1
on GDD's own tests. GDD's files come in three formats and the format is tied to the source, so the model could have
learned the format instead of the content.

## What is known about the data (counted from the file names, no model output)

| GDD test subset | real | manipulated |
|---|---|---|
| in-domain | 250 JPEG (Million-AID), 500 TIFF (fMoW, xBD) | 450 PNG (NeDS, Flux2-klein, Flux2-dev), 300 TIFF (R3GAN, DiffusionSat) |
| cross-generator | 333 JPEG, 667 TIFF | 667 PNG (GeoSynth, SD 3.5 medium), 333 TIFF (RSPaint) |
| cross-domain | 667 TIFF (OrbitalNet, Inria), 333 PNG (DOTA) | 667 PNG, 333 TIFF (same fakes as cross-generator) |
| local edits | 170 JPEG, 330 TIFF | 166 PNG, 334 TIFF |

JPEG occurs only among real images. PNG occurs only among manipulated images, except the DOTA real images of the
cross-domain subset. TIFF occurs in both classes of every subset.

Known when this was written: the whole-subset results of the GDD-trained models (AUC, detection and false-alarm
rates; supplement Table S25), among them a false-alarm rate of 0.18 on the cross-domain subset against 0.04 to 0.05
on the other three. No per-format or per-source number of these models had been computed.

## Check A: same format in both classes (saved per-image scores, no new inference)

From `cross_gddtrain_s{42,43,44}_gdd_*_metrics.per_image.json`, score P(manipulated), per seed, then mean and
sample standard deviation over the three seeds:

1. AUC of TIFF real against TIFF manipulated images, in each of the four subsets, next to the AUC on the whole subset.
2. False-alarm rate at threshold 0.5 per real source, and detection rate at 0.5 per generator or manipulation type,
   each listed with its format. Of particular interest: the DOTA real images (PNG) against the TIFF real images of
   the cross-domain subset.

## Check B: every image re-encoded in one format (new inference)

`eval_cross_dataset.py --degrade jpeg:90` (the existing switch of the robustness experiment; the decoded image is
re-encoded as JPEG quality 90 at native size before the usual resize), the three GDD-trained checkpoints, the four
GDD test subsets. Output files `gddfmt_jpeg90_s{42,43,44}_gdd_*_metrics.json`. Quality 90 is the mildest setting of
the robustness experiment; no other quality is tried. AUC, detection and false-alarm rate next to the unmodified ones.

## Reading, fixed here

- **No sign of a format cue** if, on the in-domain and the cross-generator subset, the TIFF-only AUC (A1) is at most
  0.02 below the whole-subset AUC, and the false-alarm rate on the DOTA real images is at most 0.10 above that on the
  TIFF real images of the cross-domain subset, and re-encoding (B) lowers no subset's AUC by more than 0.02.
- **Sign of a format cue** if the TIFF-only AUC is more than 0.05 below the whole-subset AUC on either of those two
  subsets, or the DOTA false-alarm rate is more than 0.20 above that of the TIFF real images.
- Anything between is reported as mixed, with the numbers.

## Limits, named with the result

- Format and source are tied in GDD (each source has one format), so a difference between formats can also be a
  difference between sources. Check A cannot separate the two for JPEG and PNG; the TIFF-only AUC is the clean part.
- Re-encoding as JPEG does not remove traces of an earlier JPEG compression and may remove generator traces, so a drop
  under B is not proof of a format cue; no drop is evidence against one.
- Not done: re-encoding the outside datasets, re-encoding the training set and retraining.

The result is reported whichever way it comes out.
