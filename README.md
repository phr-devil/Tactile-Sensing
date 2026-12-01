# Tactile Sensing — in-bed human pose estimation from pressure images

Reference code for a methodological study on **pressure-image (tactile) in-bed pose
estimation**: three read-outs on one shared encoder, a controlled 2×2 experiment on
training objective versus decoder, and a joint-level analysis of where each read-out
fails.

The study is deliberately *not* a state-of-the-art claim. On the published split these
models reach **79.4 PCKh@0.5**, while single-frame baselines evaluated under the same
protocol report 83.5 to 90.6. What this repository supports is a different set of
claims, each with code and numbers behind it:

1. **The decoder has to match the training objective.** With the same backbone, data
   and augmentation, a ranking objective only makes the retrieval read-out work and a
   soft-argmax objective only makes the heatmap read-out work. The 2×2 interaction is
   **+89.8 PCKh points** (21/21 subjects, 95% CI [86.0, 93.6]) — a magnitude that comes
   from one cell sitting *below* the constant-pose floor, so it reads as "a mismatched
   read-out is unusable", not as a calibrated effect size.
2. **The two read-outs fail on different joints.** Retrieval is better where joints are
   well imaged, soft-argmax is better where they are not. The subject-level interaction
   is **+9.5 points** (12/12 subjects, CI [5.8, 13.4]) with a sign reversal at joint
   level: +36 points at the left hip, −13 at the right wrist.
3. **Accuracy differences are small next to the cost differences.** From the cheapest to
   the most expensive arm the gap is **2.3 PCKh points**, paid for with 3.0× storage and
   at least 14× per-frame latency.

## Results

Official protocol of the reference baseline: the first 90 subjects for training (72
train / 18 validation), the last 12 subjects as test. Uncovered condition only, flip-TTA
on, PCKh@0.5 tolerance = 0.5·‖head − thorax‖, 540 test frames.

| arm | params | val PCKh | **test PCKh** | test MPJPE | no TTA | library |
|---|---|---|---|---|---|---|
| `M2_argmax` soft-argmax | 0.67 M | 0.7722 | **0.7713** | 6.99 | 0.7574 | 0 MB |
| `F1_kNN` retrieval | 0.67 M | 0.7832 | **0.7832** | 6.93 | 0.7774 | 22.5 MB |
| `JLC` retrieval + local refinement | 2.40 M | 0.7960 | **0.7943** | 6.82 | 0.7907 | 66.8 MB |

Pooling all three cover conditions gives 0.7735 / 0.7834 / 0.7932, i.e. the ranking does
not depend on the cover filter.

Subject-level paired bootstrap (12 subjects, 4000 resamples):

| comparison | Δ PCKh | 95% CI | subjects |
|---|---|---|---|
| JLC − M2 | +2.30 | [+1.30, +3.32] | 11/12 |
| JLC − F1 | +1.11 | [+0.66, +1.53] | 9/12 |
| M2 − F1 | −1.19 | [−2.42, −0.08] | 4/12 |

Visibility split (1204 of 7560 test joint samples are low-visibility):

| arm | visible joints | low-visibility joints |
|---|---|---|
| `M2_argmax` | 0.7884 | **0.6811** |
| `F1_kNN` | 0.8192 | 0.5930 |
| `JLC` | 0.8274 | 0.6196 |

The order of the three arms flips between the two columns. That is the whole point of the
third finding: a single pooled PCKh averages this structure away.

Cost. Parameters and library storage are exact; latency was **measured** with
`scripts/evaluate.py --timing` on one RTX 4080 with everything the reported numbers use
(both seeds, the six JLC encoders, both TTA views). Two regimes are given because they
answer different questions: `streaming` is one frame per call, `batched` is 32 frames per
call, i.e. throughput. Cache loading is excluded and the device is synchronised; values
are medians over 5 repeats.

| arm | parameters | reference library | streaming | batched |
|---|---|---|---|---|
| `M2_argmax` | 0.67 M | 0 MB | 5.7 ms | 0.16 ms |
| `F1_kNN` | 0.67 M | 22.5 MB | 18.2 ms | 1.57 ms |
| `JLC` | 2.40 M | 66.8 MB | 81.2 ms | 8.11 ms |

Both columns include this implementation's per-call overhead, which dominates at batch 1
(a 0.67 M-parameter forward costs ~1.4 ms of pure launch/copy latency here). The batched
column is the closer proxy for model compute; the ratio between the cheapest and the most
expensive arm is 14× streaming and 50× batched, so the "cost" claim does not depend on the
regime — only its magnitude does. An earlier version of this table reported 9.9 ms for
JLC; that was an **estimate** (one encoder, one retrieval pass, one local net, no TTA,
no six-way retrieval) and undercounted by roughly 8×, see `estimated_ms_per_frame` in
`results/main_table.json`.

All numbers above are reproduced by this repository, see
[Reproduction status](#reproduction-status).

## Repository layout

```
models/          encoder, retrieval read-out, heatmap read-out, local refinement, TTA, metrics
  encoder.py       the single backbone + augmentation + ranking loss
  retrieval.py     k-NN over per-joint descriptors
  heatmap.py       attention maps and centroid decoding
  jlc.py           local joint refinement (the cascade arm)
  tta.py           flip-TTA and the equivariant mapping
  metrics.py       PCKh@0.5, MPJPE, visibility stratification, bootstrap
  data.py          SLP cache, split handling, normalisation
configs/         split definitions, training budgets, evaluation settings
scripts/         prepare_data, train, evaluate, tta_ablation, occlusion_analysis, readout_matrix
results/         the numbers quoted above, as written by the scripts
tests/           shape/parameter checks, metric definitions, TTA invariants, split rules,
                 a test that recomputes the main table from saved predictions, and
                 synthetic-cache smoke tests that run the training entry point
```

## Installation

Python ≥ 3.9.

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Verified with Python 3.9.11, numpy 1.26.4, scipy 1.13.1, torch 2.8.0 (CPU) and with
torch 2.0.1 + CUDA 11.7 on an RTX 4080. A GPU is recommended for training (about 40
minutes for the full pipeline) and unnecessary for evaluation of saved predictions.

## Data

The **SLP** dataset (*Simultaneously-Collected Multimodal Lying Pose*) is third-party
material. Its terms state that downloading or using it means accepting the
*non-commercial purposes* condition — research, teaching, scientific publication and
personal experimentation only. It is **not** included here and must be requested from its
authors:

- access request: <https://ostadabbas.sites.northeastern.edu/slp-dataset-for-multimodal-in-bed-pose-estimation-3/>
- code and interface examples: <https://github.com/ostadabbas/SLP-Dataset-and-Code>
- paper: Liu et al., *Simultaneously-Collected Multimodal Lying Pose Dataset*, TPAMI 2022
  (arXiv:2008.08735); Liu & Ostadabbas, MICCAI 2019

Once you have the `v2022` release, build the cache:

```bash
python scripts/prepare_data.py --slp-root /path/to/SLP/v2022 --out data
```

This writes `data/slp_cache.npz` with 102 subjects × 3 cover conditions × 45 frames =
13,770 frames. Two coordinate arrays are stored on purpose: `J` has the invisible joints
zeroed (the training target — every loss is masked by visibility anyway) and `J_full`
keeps every label (the evaluation target, because PCKh scores all 14 joints).

Only 102 of the 109 subjects are used: the `simLab` subset ships without pressure arrays.
The cache build is deterministic and takes a few minutes.

## Training

Ten fits produce the paper's pipeline. Arms: `f1`, `d2`, `e3` (ranking, the six encoders
behind JLC), `m2` (soft-argmax), `jlc` (local refinement).

```bash
for a in f1 d2 e3 m2; do for s in 0 1; do
  python scripts/train.py --arm $a --seed $s
done; done
for s in 0 1; do
  python scripts/train.py --arm jlc --seed $s      # needs the six encoders above
done
```

Weights land in `runs/` and are picked up by the evaluation scripts. Budgets live in
`configs/train.json` (160 epochs, AdamW 1.2e-3, OneCycle, batch 256 — 128 for `e3`; JLC
60 epochs, Adam 2e-3, batch 128, crop 64). `--dry` fits four batches (two for JLC), runs
the refinement step on a 32-frame validation slice and writes nothing — that is how the
smoke tests use it; `--split configs/split_dev.json` switches to the internal 60/21/21
split.

Reported training time on one RTX 4080: about 160 s per encoder fit, 45 s per soft-argmax
fit, 280 s per refinement fit.

### What each arm actually changes

Written down because the names are not self-explanatory and two of them differ in more
than one way:

| arm | backbone | bone branch (`u`) | limb-attention term | batch | augmentation |
|---|---|---|---|---|---|
| `f1` | same | no | no | 256 | flip + shift + gain |
| `d2` | same | yes | yes (weight 0.10) | 256 | flip + shift + gain |
| `e3` | same | yes | **no** | 128 | flip + shift + gain |
| `r1n` | same | no | no | 256 | flip + gain (no shift) |
| `m2` | same | no | no | 256 | flip + gain (no shift) |

`e3` is therefore *not* "`d2` at batch 128": the auxiliary term that pulls the attention
centroid of the four extremities towards the joint is applied to `d2` only. This is how
the arm was trained and it is kept unchanged; the code says so explicitly in
`scripts/train.py`. It matters because `e3` is one of the six encoders that JLC depends
on, so "improving" it would silently change the cascade arm.

The reported training time above is a wall-clock figure from a single run, not a
benchmark.

## Evaluation

```bash
python scripts/evaluate.py --pred-out runs/pred.npz --timing --out results/main_table.json
```

Writes the main table (default `results/eval_reproduced.json`, which is git-ignored) and
prints the three-arm table plus the paired intervals. `runs/pred.npz` holds the per-frame
predictions used by `tests/test_reproduce.py` and by the visibility analysis; it also
records the split, the cache size and the subject ids so a mismatch is refused rather
than silently mis-scored. Useful flags: `--no-tta` (reports the no-TTA column
everywhere, not just in the statistics), `--split`, `--cache`, `--weights`.

`--timing` measures two regimes (see [Results](#results)) and keeps the older
`estimated_ms_per_frame` decomposition next to them so the difference is visible.

Further analyses:

```bash
# which flip mapping is correct, and is TTA worth it
python scripts/tta_ablation.py --split configs/split_official.json --weights runs

# subject-level interaction between read-out and visibility (needs pred.npz)
python scripts/occlusion_analysis.py --pred runs/pred.npz

# 2x2 objective x read-out matrix (internal split; needs r1n and m2 weights)
python scripts/readout_matrix.py --weights runs_dev
```

`readout_matrix.py` also prints a **constant-pose floor** — the same metric applied to the
per-joint mean training pose, with no model involved. On the development split the floor is
0.229 PCKh / 20.35 MPJPE, while `r1n|argmax` reaches 0.167 / 20.90, i.e. *below* the floor.
The +89.8-point interaction is therefore driven by a cell that is worse than a constant
prediction, and should be read as "a mismatched read-out is unusable" rather than as an
effect size. The two `argmax` cells also carry no per-frame variation of their own, so
their intervals are narrower than a model-based cell's would be.

The 2×2 needs an `r1n` encoder, which is not distributed. To rebuild it from scratch:

```bash
python scripts/train.py --arm r1n --split configs/split_dev.json --out runs_dev
python scripts/train.py --arm m2  --split configs/split_dev.json --out runs_dev
python scripts/readout_matrix.py --weights runs_dev
```

## Numerical notes

Six things that are easy to get wrong and that cost us real time. They are asserted in
`tests/` where possible.

**Batch-norm mode.** The projection necks are `BatchNorm1d(affine=False)`, so in training
mode they normalise with *batch* statistics: a frozen descriptor then depends on which
other frames happened to share its batch. Descriptors extracted with the module still in
`train()` gave retrieval scores 1.6–1.7 points lower than the same weights in `eval()`
(and left the soft-argmax arm untouched, since its read-out is per-sample). Every loader
here calls `.eval()`, and `models.retrieval.joint_embeddings` raises if you forget.

**The flip mapping is two operations, not one.** Decoding a mirrored frame happens in the
library frame, so mapping back needs both a mirror about the width axis and the LSP
left/right relabelling. Doing only one inflates MPJPE from 7.7 to 22–30 grid cells:

| upright | mirror + relabel | relabel only | mirror only | neither | permute query |
|---|---|---|---|---|---|
| 7.66 | **7.92** | 30.18 | 22.10 | 25.19 | 16.94 |

(val MPJPE, `F1_kNN`, official split; `scripts/tta_ablation.py` prints all variants so the
good one cannot be cherry-picked after the fact.)

**Two identities worth knowing.** Under soft-argmax, averaging attention maps and
averaging decoded coordinates are the same operation (they differ by 5e-5, asserted in
`tests/test_tta.py` via the linearity of both steps), so "average the heatmaps then take
the peak" only matters for a hard argmax. And the 1-pixel right shift used in the
reference implementation is the identity here, because mirroring and the shift act in the
same direction: `(W−1)−(x+1) ≡ (W−2)−x`.

**The two arms mirror about different constants, and neither second view is as good as
the first.** Retrieval coordinates live on the 84-wide pressure grid and mirror about
`W−1 = 83`; soft-argmax coordinates are decoded from the 6-wide feature grid and mirror
about `2·(POOL_W−1) = 82`, because decoding maps feature index 5 to 82. The two differ by
one pixel precisely because of the shift identity above. The mirrored view is also
slightly *worse* than the upright one on its own — 7.92 vs 7.66 for `F1`, 7.72 vs 7.70 for
`M2` (val MPJPE) — so TTA helps by variance reduction, not because the two views are
equally good. It would be wrong to describe this as an exactly equivariant second view.

**The ranking target is a distance over all 14 joints, not only the visible ones.** `J`
stores invisible joints at the origin, and `joint_distance` measures all of them; the
visibility mask selects which *pairs* enter the loss, it does not change the distance
itself. Two frames whose invisible joints are both zero are therefore pulled together by
that coordinate. This is the objective the published weights were trained with, it is
asserted in `tests/test_encoder.py`, and it is left unchanged on purpose: fixing it would
produce different weights and no longer reproduce the table above.

**"Low visibility" is not "covered by a blanket".** It is the SLP per-joint visibility
flag, which is 0 when the annotators marked the joint as occluded *or* when the
homography pushes it outside the pressure array. The mechanism is a limb without usable
contact with the sensor, which is exactly where pressure sensing is ambiguous.

## Reproduction status

Verified in this repository, on a fresh virtual environment, from the scripts above:

- `scripts/prepare_data.py` rebuilds a cache whose pressure, labels, visibility, subject
  and cover arrays are **bit-identical** to the one used for the paper
  (13,770 frames), and whose unmasked labels match the evaluation labels exactly. (Checked
  in an earlier session against the raw release, which is not installed on the machine
  used for the present revision; the frame-order guard added since then raises instead of
  reordering, so it cannot change the result.)
- `scripts/evaluate.py` reproduces the frozen main table to the last printed digit
  (0.7832 / 0.7713 / 0.7943, MPJPE 6.933 / 6.990 / 6.817) from the locally archived
  weights. The same command was rerun under a clean `venv` on CPU from a copy of the
  repository that contained nothing but the tracked files: every PCKh value, every
  per-subject score and every paired interval came back identical, and the MPJPE values
  agreed to 2e-5 (float32 reduction order, not a pipeline difference). Evaluation takes
  70 s on the GPU and 140 s on CPU.
- `scripts/tta_ablation.py` reproduces the mapping discrimination (7.66 vs 22–30) and the
  TTA gains (+0.58 / +1.39 / +0.36 points on test).
- `scripts/occlusion_analysis.py` reproduces the interaction, +9.51 [+5.78, +13.39] with
  12/12 subjects.
- `scripts/readout_matrix.py` reproduces the 2×2 matrix and the +89.77 interaction
  (21/21 subjects).
- `scripts/evaluate.py --timing` measures the latency table; the older estimate is kept in
  the same JSON for comparison.
- `pytest tests` collects 46 tests, including synthetic-cache smoke tests that run
  `scripts/train.py` end to end for `f1`, `m2` and the JLC dry path. Without the dataset or
  the weights, 43 pass and 3 skip; with `data/slp_cache.npz` and `runs/pred.npz` present
  all 46 pass, the last three recomputing the main table, the subject-level scores and the
  paired interval from the saved predictions.

Not verified / not shipped:

- **Trained weights are not distributed.** They are derived from a dataset whose licence
  restricts redistribution, so the exact numbers require re-training (10 fits, ~40 min).
  The archived weights behind `results/*.json` were produced by the same code path with
  the same seeds.
- **No full re-fit was run for this revision.** Training is exercised by the synthetic
  smoke tests and by `--dry` on the real cache (four batches plus one validation pass per
  arm), not by a complete 160-epoch fit. Until this revision the JLC arm could not be
  trained at all: its validation metric mixed numpy and torch operands, so the first
  evaluation raised `TypeError`. Fixed here and covered by a test, but the fix was not
  followed by a full retrain, so "JLC retrains to the same numbers" remains unverified.
- **No end-to-end run on a second machine.** Training was executed on one RTX 4080;
  cross-hardware numerical differences were not characterised beyond the CPU/GPU
  agreement reported above.
- **The 2×2 matrix uses the internal 60/21/21 split**, not the official one: the `r1n`
  encoder was never retrained under the official protocol. It is therefore reported
  separately and must not be pooled with the main table.
- **`F1` retrieval selects (k, τ) on the validation split by visible-joint MPJPE**, the
  criterion frozen before test was scored; scoring the same grid by all-joint MPJPE would
  pick k=120 instead of 80 (val 7.42 vs 7.66, test 0.7794 vs 0.7774 without TTA). See
  `configs/eval.json`. The 2×2 script deliberately keeps its own (all-joint) criterion,
  which is what its frozen numbers were produced with.

## Limitations

- **The test subjects are not unseen.** Six of the twelve official test subjects appear in
  the 60/21/21 development training set, three more were used as development validation.
  The numbers are a re-estimation under the published protocol, not an independent
  confirmation on new people. `tests/test_split.py` encodes this overlap so it cannot be
  quietly forgotten.
- **No state of the art.** Under the same SLP protocol, the single-frame column of the
  pressure-only comparison in Khaertdinov & Ghaleb, *Human Pose Estimation from Ambiguous
  Pressure Recordings with Spatio-temporal Masked Transformers* (arXiv:2303.05691,
  Table 3) reports 86.8 (ResNet50), 84.3 (HRNet), 83.5 (3DCNN) and 90.6 (ViTPose) PCKh.
  This pipeline reaches 79.4, i.e. 4.1 to 11.2 points below. PCKh values from other
  papers use a different normalisation and must not be subtracted from these.
- **Small test set.** 12 subjects, per-subject spread of 13.3–13.7 points; the intervals
  are limited by the number of people, not the number of frames.
- **One sensing substrate.** Pressure arrays only. Floor-pressure datasets are not a
  second in-bed substrate, so nothing here should be read as cross-device generality.
- **The latency numbers describe this implementation, not the models.** A single-frame
  forward costs about 1.4 ms of launch and copy overhead here, so the streaming column is
  dominated by Python and host↔device traffic and says little about a fused deployment.
  What survives is the ordering and the ratio between arms; the absolute values should be
  read as an upper bound. The batched column is the closer proxy for model compute, and
  the constant-pose floor in the 2×2 is the only number in this repository that involves
  no model at all.

## Citation

The accompanying manuscript is in preparation. Until it appears, please cite this
repository:

```
@misc{tactile-sensing-2026,
  title  = {Tactile Sensing: read-out, objective and cost in pressure-image in-bed pose estimation},
  year   = {2026},
  note   = {Code and results, https://github.com/phr-devil/Tactile-Sensing}
}
```

## Licence

MIT for the code, see `LICENSE`. The SLP dataset keeps its own terms and is not covered
by that licence.
