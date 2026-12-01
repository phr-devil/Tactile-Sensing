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
   **+89.8 PCKh points** (21/21 subjects, 95% CI [86.0, 93.6]). Its magnitude is set by
   one cell that lands **6.2 points below a constant pose** (paired per-subject CI
   [−8.2, −4.2], 19/21 subjects below), so it reads as "a mismatched read-out is
   unusable", not as a calibrated effect size.
2. **The two read-outs fail on different joints.** Retrieval is better where joints are
   well imaged, soft-argmax is better where they are not: on test, `M2 − F1` is
   **−3.07 points on visible joints** (1/12 subjects positive) and **+8.91 on
   low-visibility joints** (11/12). The subject-level interaction is **+9.5 points**
   (12/12 subjects, CI [5.8, 13.4]). At joint level the reversal is one-sided:
   **+36 points at the left hip** (CI [20, 52]) but **−13 at the right wrist**, whose
   interval straddles zero ([−34, 6]).
3. **Accuracy differences are small next to the cost differences.** From the cheapest to
   the most expensive arm the gap is **2.3 PCKh points**, paid for with 3.0× storage and
   about **13× per-frame latency** (streaming; 50× batched).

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

Visibility split (1204 of 7560 test joint samples are low-visibility). The strata are
per-joint samples from 12 people, so they are not independent; the intervals below are
paired bootstraps over *subjects* (`scripts/occlusion_analysis.py`):

| arm | visible joints | low-visibility joints |
|---|---|---|
| `M2_argmax` | 0.7884 | **0.6811** |
| `F1_kNN` | 0.8192 | 0.5930 |
| `JLC` | 0.8274 | 0.6196 |

Paired, per stratum:

| comparison | visible joints | low-visibility joints |
|---|---|---|
| `M2 − JLC` | −3.89 [−4.95, −2.89] 0/12 | **+5.62 [+2.36, +9.10] 9/12** |
| `M2 − F1` | −3.07 [−4.31, −1.97] 1/12 | **+8.91 [+6.00, +11.96] 11/12** |
| `JLC − F1` | +0.82 [+0.39, +1.29] 11/12 | +3.29 [+0.25, +6.44] 8/12 |

`M2` overtakes both retrieval arms on low-visibility joints, and the reversal is resolved
in both directions for those two contrasts. `JLC − F1` points the same way but its
difference-in-differences interval contains zero (2.47 [−0.81, +5.75], 8/12): an ordering
flip is established for soft-argmax versus retrieval, not for the cascade versus plain
retrieval. A single pooled PCKh averages all of this away.

Cost. Parameters and library storage are exact; latency was **measured** with
`scripts/evaluate.py --timing` on one RTX 4080 with everything the reported numbers use
(both seeds, the six JLC encoders, both TTA views **and the TTA fusion**). Two regimes are
given because they answer different questions: `streaming` is one frame per call, `batched`
is 32 frames per call, i.e. throughput. Every cell uses the same 5 repeats after 2 warm-up
calls, cache loading is excluded and the device is synchronised.

| arm | parameters | reference library | streaming | batched |
|---|---|---|---|---|
| `M2_argmax` | 0.67 M | 0 MB | 5.2 ms | 0.16 ms |
| `F1_kNN` | 0.67 M | 22.5 MB | 15.6 ms | 1.47 ms |
| `JLC` | 2.40 M | 66.8 MB | 70.1 ms | 7.96 ms |

Both columns include this implementation's per-call overhead, which dominates at batch 1
(a 0.67 M-parameter forward costs ~1.3 ms of pure launch/copy latency here). The batched
column is the closer proxy for model compute; the ratio between the cheapest and the most
expensive arm is 13× streaming and 50× batched, so the "cost" claim does not depend on the
regime — only its magnitude does. The absolute values do move between sessions: the same
code measured 5.7 / 18.2 / 81.2 ms streaming in an earlier session and 5.2 / 15.6 / 70.1 ms
here, i.e. ±15% on the same card, which is why the table quotes one session and the claim
rests on the ordering and the ratio. An earlier version of this table reported 9.9 ms for
JLC; that was an **estimate** built from per-component timings (one encoder, one retrieval
pass, one local net, no TTA, no six-way retrieval, no fusion). Recomputed on the same basis
from this session's components it is 14.8 ms, i.e. still 4.7× below the 70.1 ms
measurement — the undercount is a property of the decomposition, not of the session. The
decomposition itself is kept in `estimated_ms_per_frame` in `results/main_table.json` so
the gap stays visible.

Every number above is recomputed from the archived weights by the scripts in this
repository, and `tests/test_results_traceable.py` fails if this file and the result files
disagree. What is *not* verified is a full retrain — see
[Reproduction status](#reproduction-status), which separates the two.

## Repository layout

```
models/          encoder, retrieval read-out, heatmap read-out, local refinement, TTA, metrics
  encoder.py       the single backbone + augmentation + ranking loss
  retrieval.py     k-NN over per-joint descriptors
  heatmap.py       attention maps and centroid decoding
  jlc.py           local joint refinement (the cascade arm)
  tta.py           flip-TTA and the left/right mapping back to the upright frame
  metrics.py       PCKh@0.5, MPJPE, visibility stratification, bootstrap
  data.py          SLP cache, split handling, normalisation
configs/         split definitions, training budgets, evaluation settings
scripts/         prepare_data, train, evaluate, tta_ablation, occlusion_analysis, readout_matrix
results/         the numbers quoted above, as written by the scripts
tests/           shape/parameter checks, metric definitions, TTA invariants, split rules,
                 a test that recomputes the main table from saved predictions,
                 synthetic-cache smoke tests that run the training entry point and assert
                 that it takes gradient steps, and a file that pins every number quoted in
                 this README to a field in results/*.json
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
13,770 frames, sorted by (subject, cover, frame), and `data/cache_meta.json` carrying the
sha256 of the arrays it just wrote. Two coordinate arrays are stored on purpose: `J` has
the invisible joints zeroed and `J_full` keeps every label. `J_full` is the evaluation
target because the PCKh protocol scores all 14 joints; `J` is the training target, and the
zeroing there is **not** inert — see "the ranking target" under
[Numerical notes](#numerical-notes).

The cache is checked on every load: the rows must be sorted by (subject, cover, frame) and
unique, because the split is defined over frame *indices*, and a reordered cache would score
different frames against each other without any error. `models.data.load_cache` raises
rather than guessing, and every script records the cache digest in its output, including
`runs/pred.npz`, which is refused if the digest does not match the cache it is scored
against.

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

Each fit writes `meta_*.json` next to its checkpoint with `grad_steps`, `params_changed`
and the last epoch loss, so "the optimiser ran" is recorded rather than assumed: a fit
whose loader yields no batch would otherwise write its initial weights and be
indistinguishable from a real one. `tests/test_pipeline.py` asserts that the metadata
reports at least one step and that tensors actually moved, for `f1`, `m2` and JLC.

For the 2×2 in `scripts/readout_matrix.py`, both arms must be rebuilt on the internal split
with **both seeds**, because the matrix averages the two seeds like every other arm:

```bash
for a in r1n m2; do for s in 0 1; do
  python scripts/train.py --arm $a --seed $s --split configs/split_dev.json --out runs_dev
done; done
python scripts/readout_matrix.py --weights runs_dev --out results/readout_matrix.json
```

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
records the split, the frame indices, the subject ids, the cache size and the **sha256 of
the cache and of the split file**, so a mismatch is refused rather than silently
mis-scored. Useful flags: `--no-tta` (reports the no-TTA column everywhere, not just in the
statistics), `--split`, `--cache`, `--weights`.

`--timing` measures two regimes (see [Results](#results)) with one repeat count for every
cell, includes the TTA fusion step, and keeps the older `estimated_ms_per_frame`
decomposition next to them so the difference stays visible.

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
0.229 PCKh / 20.35 MPJPE; `r1n|argmax` reaches 0.167 / 20.90, and the paired per-subject
difference against the floor is **−6.23 points, CI [−8.15, −4.16], 19/21 subjects below**.
The +89.8-point interaction is therefore driven by a cell that is worse than a constant
prediction, and should be read as "a mismatched read-out is unusable" rather than as an
effect size. The floor is defined on this split with these 21 subjects and is not
transferable to the official test set, where no such reference is computed.

Both `argmax` cells are deterministic functions of their encoder (no sampling, no retrieval
library), so their subject bootstrap measures between-subject spread only. That is why the
argument rests on the floor rather than on the width of the interval.

The 2×2 needs an `r1n` encoder, which is not distributed, and both arms are used with both
seeds (the matrix averages the two seeds like every other arm). To rebuild from scratch:

```bash
for a in r1n m2; do for s in 0 1; do
  python scripts/train.py --arm $a --seed $s --split configs/split_dev.json --out runs_dev
done; done
python scripts/readout_matrix.py --weights runs_dev --out results/readout_matrix.json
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
`M2` (val MPJPE) — while averaging the two is better than either (+0.91 / +1.31 / +0.40 val
PCKh points). The usual reading is **variance reduction**: two correlated estimates of the
same pose, each noisier than their average. That reading is an interpretation, not a
measurement — this repository records no variance estimate anywhere — and it is why the
second view is never described here as exactly equivariant.

**The ranking target is a distance over all 14 joints, not only the visible ones.** `J`
stores invisible joints at the origin, and `joint_distance` measures all of them; the
visibility mask selects which *pairs* enter the loss, it does not change the distance
itself. Two frames whose invisible joints are both zero are therefore pulled together by
that coordinate. This is the objective the published weights were trained with, it is
asserted in `tests/test_encoder.py`, and it is left unchanged on purpose: fixing it would
produce different weights and no longer reproduce the table above. How much that term
contributes to the result is **not** quantified anywhere in this repository — it would take
a retrain, which is exactly what the frozen numbers forbid.

**"Low visibility" is not "covered by a blanket".** It is the SLP per-joint visibility
flag, which is 0 when the annotators marked the joint as occluded *or* when the
homography pushes it outside the pressure array. The mechanism is a limb without usable
contact with the sensor, which is exactly where pressure sensing is ambiguous.

## Reproduction status

Three different things are easy to conflate here, so they are kept apart: *recomputation
from archived weights*, *the training code runs*, and *a full retrain reproduces the
numbers*. Only the first two are verified in this repository.

**Verified — recomputation from the archived weights** (needs `data/slp_cache.npz` and the
weights; no training):

- `scripts/evaluate.py` reproduces the frozen main table to the last printed digit
  (0.7832 / 0.7713 / 0.7943, MPJPE 6.933 / 6.990 / 6.817). Rerun under a clean `venv` on
  CPU from a copy of the repository that contained nothing but the tracked files: every
  PCKh value, every per-subject score and every paired interval came back identical, and
  the MPJPE values agreed to 2e-5 (float32 reduction order, not a pipeline difference).
  70 s on the GPU, 140 s on CPU.
- `scripts/tta_ablation.py` reproduces the mapping discrimination (7.66 upright, 7.92 with
  both operations, 22.10 / 30.18 with one of them) and the TTA gains (+0.58 / +1.39 / +0.36
  points on test).
- `scripts/occlusion_analysis.py` reproduces the interaction (+9.51 [+5.78, +13.39], 12/12)
  and the per-stratum paired contrasts in the visibility table.
- `scripts/readout_matrix.py` reproduces the 2×2 matrix, the constant-pose floor and the
  +89.77 interaction (21/21).
- `scripts/evaluate.py --timing` measures the latency table; the older estimate is kept in
  the same JSON for comparison.

**Verified — the training code runs end to end** (needs neither the dataset nor the
weights):

- `pytest tests` collects 69 tests. Nineteen of them live in `tests/test_pipeline.py`: they
  build a synthetic cache, run `scripts/train.py` for `f1` and `m2`, run the JLC fit and its
  dry path, and assert that the optimiser took at least one step and that parameters moved.
  Sixteen more (`tests/test_results_traceable.py`) pin every number quoted in this README to
  a field in `results/*.json`. Without the dataset or the weights, 66 pass and 3 skip; with
  `data/slp_cache.npz` and `runs/pred.npz` present all 69 pass, the last three recomputing
  the main table, the subject-level scores and the paired interval from the saved
  predictions.
- `--dry` on the **real** cache completes for `f1`, `m2` and JLC (four batches, two for
  JLC, plus one validation pass) and writes nothing.

**Verified — the cache build is deterministic** (earlier session, against the raw release):

- `scripts/prepare_data.py` rebuilds a cache whose pressure, labels, visibility, subject and
  cover arrays are **bit-identical** to the one used here (13,770 frames), and whose
  unmasked labels match the evaluation labels exactly. The raw release is not installed on
  the machine used for this revision, so the check was not repeated here; the frame-order
  guard and the digest added since then raise instead of silently reordering, so they cannot
  change the result.

**Not verified — a full retrain.**

- **Trained weights are not distributed.** They derive from a dataset whose licence
  restricts redistribution, so the exact numbers require re-training (10 fits, ~40 min).
- **No full re-fit was run for this revision.** Training is exercised by the smoke tests and
  by `--dry`, not by a 160-epoch fit. The JLC arm could not be trained at all before the
  numpy/torch fix in this revision; the fix is covered by a test, but it was not followed by
  a retrain, so "JLC retrains to the same numbers" is **unverified**. The archived JLC
  weights behind `results/*.json` were produced by the research code, not by this
  repository's training entry point.
- **No end-to-end run on a second machine.** Training was executed on one RTX 4080;
  cross-hardware numerical differences were not characterised beyond the CPU/GPU agreement
  above.
- **The 2×2 matrix uses the internal 60/21/21 split**, not the official one: the `r1n`
  encoder was never retrained under the official protocol. It is reported separately and
  must not be pooled with the main table.
- **`F1` retrieval selects (k, τ) on the validation split by visible-joint MPJPE**, the
  criterion frozen before test was scored; scoring the same grid by all-joint MPJPE would
  pick k=120 instead of 80 (val 7.42 vs 7.66, test 0.7794 vs 0.7774 without TTA). See
  `configs/eval.json`. The 2×2 script deliberately keeps its own (all-joint) criterion,
  which is what its frozen numbers were produced with.

### Negative and null results, and where they live

None of these are incidental: each one is a claim the paper has to make, so each is tied to
a field in a tracked result file, and `tests/test_results_traceable.py` fails if the README
and the file drift apart.

| result | value | field | script |
|---|---|---|---|
| The cascade buys little over plain retrieval | +1.11 pp [0.66, 1.53], 9/12 | `paired_bootstrap.JLC-F1_kNN` (main table) | `evaluate.py` |
| Pooled, soft-argmax loses to retrieval | −1.19 pp [−2.42, −0.08], 4/12 | `paired_bootstrap.M2_argmax-F1_kNN` | `evaluate.py` |
| No resolved re-ranking between JLC and F1 | 2.47 [−0.81, +5.75], 8/12 | `interaction.JLC-F1_kNN` | `occlusion_analysis.py` |
| The visibility reversal is one-sided at joint level | +36.4 [20.4, 52.4] at j03 vs −12.8 [−33.6, 6.0] at j06 | `per_joint_interaction` | `occlusion_analysis.py` |
| A mismatched read-out is worse than a constant pose | 0.167 vs 0.229 floor, −6.23 pp [−8.15, −4.16], 19/21 | `constant_pose_floor.below_floor` | `readout_matrix.py` |
| The mirrored view is not as good as the upright one | 7.92 vs 7.66 (val MPJPE) | `mpjpe_by_mapping.F1_kNN.val` | `tta_ablation.py` |
| Below every cited baseline | 79.4 vs 83.5–90.6 PCKh | `table.*.test_tta.official_pck` | `evaluate.py` |
| The ranking target includes zeroed invisible joints | 14-joint distance, pair mask only | `tests/test_encoder.py` | — |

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
  forward costs about 1.3 ms of launch and copy overhead here, so the streaming column is
  dominated by Python and host↔device traffic and says little about a fused deployment. What
  survives is the ordering and the ratio between arms; the absolute values should be read
  as an upper bound and move by ~15% between sessions. The batched column is the closer
  proxy for model compute. The constant-pose floor in the 2×2 is the only *performance*
  number in this repository that involves no model at all.
- **The constant-pose floor exists only for the 2×2.** It is computed on the internal
  21-subject development split with that split's training mean. The main table has no such
  reference, so "0.77 PCKh" cannot be checked against a no-model baseline on the official
  test subjects with anything in this repository.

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
