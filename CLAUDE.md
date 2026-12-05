# CLAUDE.md — Adversarial Transfer Study

Engineering and scientific requirements for the project **"When Do Adversarial Examples Transfer
Between Models?"** (CMSC 691). This file is the contract. The PDF proposal is the statement of
intent; where the two disagree, this file wins and the discrepancy gets raised with the author.

Normative keywords: **MUST** / **MUST NOT** are hard constraints — violating one invalidates a
result. **SHOULD** is a strong default that may be overridden with a recorded reason. **MAY** is
discretionary.

---

## 1. Research question and what counts as an answer

> To what extent does input-gradient alignment between two independently trained classifiers
> predict black-box adversarial transfer between them, and what does it fail to explain?

The deliverable is a *measurement*, not a win. A result showing gradient cosine is a poor
predictor is as publishable here as the opposite, and MUST be reported with equal prominence. The
second clause of the question ("what does it fail to explain") is not a caveat section — it is
half the contribution, carried by H4 and E5.

### Hypotheses

| ID | Claim | Decided by |
|----|-------|-----------|
| H1 | Higher mean input-gradient cosine ⇒ higher transfer success | Spearman ρ over ordered pairs |
| H2 | Clean prediction agreement is a *weak* predictor (ceiling effect: accurate models agree nearly everywhere) | Same ρ, compared against H1 |
| H3 | Gradient alignment predicts FGSM transfer better than PGD transfer | Per-image ROC AUC, FGSM vs PGD |
| H4 | Much variance in transfer is *target vulnerability*, which no symmetric metric can capture | ρ before vs. after target-centering |
| H5 | Same-architecture / different-seed pairs transfer far more than cross-architecture pairs | `cnn_a ↔ cnn_a_s2` vs. all cross-arch pairs |

Each hypothesis MUST have exactly one pre-registered decision rule (§6) fixed **before** the
numbers are looked at. Rules MUST NOT be revised after seeing results; a rule that turns out to be
poorly chosen is reported as such, alongside any post-hoc analysis clearly labelled *exploratory*.

---

## 2. Scope control

| In scope (core) | Stretch, only if core is complete and verified | Out of scope |
|---|---|---|
| MNIST; 5 model specs; 1 replicate (see §10 #7) | Fashion-MNIST replication, identical code path | CIFAR / ImageNet / pretrained models |
| Untargeted FGSM and PGD, L∞, ε ∈ {0.1, 0.2, 0.3} | A *directional* similarity metric | Targeted, L2, or patch attacks |
| 5×5 transfer matrix + 3 similarity metrics | Batch-norm ablation of the most vulnerable target | Defenses, adversarial training, query-based attacks |
| Pair-level and per-image correlation analysis | Additional seeds for the seed-change pair | Ensemble / transfer-boosting attacks |

Scope rules:

- Stretch work MUST NOT begin until every core deliverable (§7) exists and has been verified by a clean end-to-end run.
- Out-of-scope items MUST NOT be added on Claude's initiative. Propose, do not implement.
- Fashion-MNIST, if attempted, MUST run through the identical code path with only a dataset flag
  changed. A forked pipeline is not a replication.

---

## 3. Threat model — binding definitions

These are measurement definitions, not prose. Code MUST match them exactly.

| Element | Definition |
|---|---|
| Attacker goal | Untargeted misclassification by the target |
| Attacker knowledge | Full white-box access to a **source** model trained on the same data distribution. **No** access to target parameters, gradients, or query outputs |
| Permitted modification | Additive δ with ‖δ‖∞ ≤ ε in [0,1] pixel space, result clipped to [0,1] |
| Budgets | ε ∈ {0.1, 0.2, 0.3} |
| FGSM | 1 step, δ = ε · sign(∇ₓ L(f_s(x), y)) |
| PGD | 40 steps, step size 2.5ε/40, uniform random start in the ε-ball, project to ε-ball and [0,1] every step |
| Defender | None. Targets are standard, undefended classifiers, evaluated unmodified |
| Success denominator | Test images that **both** source and target classify correctly on clean input. Images already misclassified never count as successes |

Non-negotiable consequences:

1. The target MUST NOT be touched during attack generation. Any code path where target parameters,
   target gradients, or target logits influence δ is a threat-model violation and a correctness
   bug, not a modelling choice.
2. ε is in **pixel** units. Input normalization MUST live inside the model module
   (`nn.Module` first layer), never in the dataset transform, so that ε means the same thing for
   every model.
3. Every generated adversarial batch MUST be asserted against ‖x_adv − x‖∞ ≤ ε + 1e-6 and
   x_adv ∈ [0,1]. These assertions stay enabled in production runs — they are cheap relative to
   the attack.

---

## 4. Experimental setup — binding

### Data

- MNIST train (60,000) split **55,000 train / 5,000 validation** under a fixed split seed that is
  identical for every model and every replicate. The split MUST NOT vary with the model seed.
- Evaluation set: the **first 2,000 test images** in canonical order — identical for every model,
  attack, budget, and replicate. No shuffling, no resampling.
- Validation is used only for the accuracy gate and sanity checks. It MUST NOT be used to select
  attack hyperparameters or to tune anything that touches a hypothesis.

### Models

All five train with Adam, lr 1e-3, batch 128, 5 epochs.

**Accuracy gate: ≥ 97% on the 5,000-image validation split.** The gate is a *validation* decision,
never a test-set one. Gating on the 2,000-image evaluation set would mean accepting or rejecting
models by their performance on the exact set every transfer number is later measured on — a
selection effect on the measurement set. Clean *test* accuracy is still reported per §5, but it
never decides whether a model is admitted.

| Name | Architecture | Role |
|---|---|---|
| `cnn_a` | 2 × conv3×3 + max-pool + dense head | Reference CNN |
| `cnn_a_s2` | Identical to `cnn_a`, different training seed | Controlled seed change (H5) |
| `cnn_b` | 3 × conv5×5, batch norm, global average pooling | Controlled architecture change |
| `lenet` | LeNet-5 style, tanh + average pooling | Smooth-activation CNN |
| `mlp` | 784-512-256-10, ReLU | Non-convolutional baseline |

- `cnn_a` and `cnn_a_s2` MUST share one architecture definition in code — the same class, the same
  hyperparameters, differing only in seed. Duplicating the class is forbidden: it would make H5
  untestable.
- A model failing the gate MUST halt the pipeline with a clear error naming the model, replicate,
  seed and accuracy. It MUST NOT be silently retrained, re-seeded until it passes, or excluded —
  re-seeding until a model passes is selection on the outcome and would bias the whole study.
  Fix the architecture or the training budget, then rerun *every* model so all share one budget,
  and record what changed and why.
- **1 replicate** (`config.N_REPLICATES = 1`, decision §10 #7). H1–H4 are decided across pairs or
  images within one run, so their rules do not need replicates; H5 rests on a single seed pair and
  is reported as a demonstration. Raising `N_REPLICATES` to 3 restores full replication with no
  code change; replicate r is then a full independent re-run of training for all five models.
- **Measured gate margins (2026-11-23, from the earlier 3-replicate setup; only rep 0 is now run),
  the two weakest models:**

  | model | rep 0 | rep 1 | rep 2 | val min | eval min |
  |---|---|---|---|---|---|
  | `cnn_b` val / eval | 97.46 / 97.40 | 98.52 / 98.25 | 97.40 / 96.85 | **97.40** | 96.85 |
  | `mlp` val / eval | 97.54 / 97.35 | 97.54 / 96.85 | 97.36 / 96.50 | **97.36** | 96.50 |

  All six clear the validation gate (min margin +0.36 pp). Three of six would have *failed* a
  gate applied to the evaluation set. Because seeds are deterministic, these are not estimates of
  a distribution — they are the actual runs the pipeline will perform, so the validation gate is
  known to hold for these six, not merely likely to.

  This is also why the gate belongs on validation on statistical grounds, independent of the
  selection-effect argument above: binomial SE at p≈0.97 is **0.22 pp on the 5,000-image
  validation split versus 0.38 pp on the 2,000-image evaluation set**. A 97% threshold applied to
  the evaluation set is close to a coin flip for any model whose true accuracy is near 97.2%, so
  it would be gating on sampling noise.

- **Clean test accuracy MUST be reported honestly, including below-97% values.** `mlp` averages
  96.90% and `cnn_b` 97.50% on the evaluation set. The report MUST NOT state or imply that all
  models reach 97% test accuracy; the 97% figure is a validation-split admission criterion. Report
  mean ± std with the n=2000 standard error alongside, so a reader can see that eval-set
  differences of a few tenths of a point are within noise.

- **Reproducibility fixture — verified 2026-11-23.** `train.py` reproduces all six validation
  accuracies **exactly** (worst |Δ| = 0.000 pp). Batched and full-batch evaluation also agree
  exactly, so evaluation batching does not shift borderline predictions for these models.
  The test suite was removed (§10 #7); `01_train.ipynb` prints validation accuracy, and rep-0
  values that differ from the table above MUST be investigated as a change in the training
  path — a reordered seeding call, a different optimiser or dataloader construction, an
  architecture edit, or a torch upgrade that shifts kernel selection. The expected values MUST NOT be updated to match new output: doing so would
  discard the only evidence that the pipeline is reproducible.

- **`cnn_b` is a compound change, not a single-factor one.** It differs from `cnn_a` in kernel
  size (5×5 vs 3×3), normalization (batch norm vs none), and head (global average pooling vs
  dense). The report MUST NOT attribute `cnn_b`'s behaviour to any one of these. Calling it a
  "controlled architecture change" is accurate only relative to the whole architecture; the
  stretch-goal batch-norm ablation (§2) is what would separate the factors, and until it is run
  the three remain confounded.

### Seed scheme

One deterministic function `seed_for(model_name, replicate) -> int`, defined in exactly one place.
Requirements: `cnn_a` and `cnn_a_s2` MUST receive different seeds within every replicate, and the
seed sets of all (model, replicate) combinations MUST be pairwise disjoint. Every trained
checkpoint records its seed in its metadata sidecar.

### Compute and determinism

- Python 3.11, PyTorch 2.7, Apple Mac Mini M4. Dependencies pinned via `uv` with a committed
  lockfile.
- Default device is **CPU**, for bit-level reproducibility — MPS does not guarantee deterministic
  reduction order for all ops, and these models are small enough that CPU cost is acceptable. MPS
  MAY be enabled by flag for exploration; any result in the report MUST come from a CPU run, and
  the device used is printed at the top of every notebook.
- Seeding MUST cover `random`, `numpy`, and `torch`, plus a seeded DataLoader shuffle generator.
- A full pipeline rerun is running `notebooks/01_train`, `02_attack`, `03_analysis` in order
  (`REUSE_EXISTING = False` in 01). Re-running on unchanged code and config MUST
  reproduce prior numbers exactly; a mismatch is a bug to be found, not noise to be tolerated.

---

## 5. Metric definitions — binding

Let f_s, f_t be source and target, L cross-entropy, y the **true** label, g_m(x) = ∇ₓ L(f_m(x), y).

| Metric | Definition |
|---|---|
| Clean test accuracy | Per model over the 2,000-image eval set; mean ± std over replicates |
| White-box attack success | Fraction of source-correct images whose adversarial version fools the **source** |
| Transfer success (s→t) | Fraction of images correct on **both** models whose source-crafted adversarial version fools t |
| Conditional transfer success (s→t) | Same, restricted to images that also fooled the source |
| Clean prediction agreement | Fraction of eval images where both models predict the same class (agreement, *not* joint correctness) |
| Gradient cosine | cos(g_s(x), g_t(x)) over flattened 784-vectors, averaged over images both models classify correctly |
| Sign agreement | Fraction of pixels where sign(g_s(x)) = sign(g_t(x)), same image set |

Measurement rules:

- Gradients are taken at the **clean** input x, with the true label, on the images both models
  classify correctly. The gradient image set and the transfer denominator are therefore the same
  set — this is intentional and MUST be preserved so metrics and outcomes are comparable per image.
- Gradient cosine and sign agreement are **symmetric** in (s,t); transfer success is **not**. This
  asymmetry is the engine of H4 and MUST be preserved in the data model: metrics keyed by
  unordered pair, transfer keyed by ordered pair.
- Per-image input gradients MUST be obtained from a batched backward pass on a per-sample-summed
  loss (valid because the loss is separable across samples), never by looping one image at a time.
- Sign agreement uses strict equality over all 784 pixels as the **primary** figure, because the
  FGSM perturbation is exactly `ε · sign(g)`, so all-pixel agreement is literally the fraction of
  the attack vector two models share. A variant restricted to pixels where both gradients are
  non-zero MUST also be computed as a robustness check.
  *Measured at initialisation (2026-11-23): exactly 0.00% of input-gradient entries are zero for
  all five architectures.* The expectation that MNIST's black borders would produce zero gradients
  is wrong — `∂L/∂x_j` sums over all weights touching pixel *j* regardless of that pixel's value,
  so exact zeros require coincidental cancellation. The two variants are therefore expected to
  coincide, and `GRAD_NORM_FLOOR` exclusions to be empty. This MUST be re-confirmed on trained
  weights and the measured exclusion count reported either way, rather than assumed.
- **Fixed batching for every attack, gradient and prediction on the eval set:**
  `config.ATTACK_BATCH_SIZE` (500, divides 2,000). Measured 2026-12-05: at exact ties inside a
  `MaxPool2d` window (frequent on MNIST's flat background), torch's CPU kernel routes the gradient
  differently for batches ≤ 8 than ≥ 16 — on untrained `cnn_a`/`cnn_b`, 21–27% of input-gradient
  signs flipped. Both choices are valid subgradients, so `cnn_a`, `cnn_a_s2` and `cnn_b` gradients
  (and hence FGSM directions, cosine and sign agreement) partly reflect a tie-breaking convention.
  Fixed batching makes this deterministic; it does not remove it. The magnitude on trained weights
  is unmeasured and SHOULD be reported as a limitation (exploratory).
- Cosine with a zero gradient vector is undefined. Such images MUST be excluded and the exclusion
  count reported, never silently coerced to 0.
- Diagonal entries of the transfer matrix are white-box success and MUST be labelled as such in
  every figure. They MUST be excluded from every pair-level correlation.

---

## 6. Experiments and pre-registered decision rules

| # | Experiment | Procedure | Output | Hypotheses |
|---|---|---|---|---|
| E1 | Transfer matrix | Attack each source with FGSM and PGD at 3 budgets; evaluate on all 5 targets | 5×5 heatmap per (attack, ε); diagonal = white-box | Baseline |
| E2 | Similarity measurement | Per image: gradient cosine, sign agreement on jointly-correct images. Per pair: clean prediction agreement | Similarity table, mean ± std over replicates | H1, H2 |
| E3 | Pair-level correlation | Spearman and Pearson between each metric and transfer success, raw and target-centered | Correlation table + scatter plots | H1, H2, H4 |
| E4 | Per-image prediction | Within each pair, does an image's gradient cosine predict whether that image transfers? | ROC AUC per (attack, ε) | H3 |
| E5 | Controlled changes and outliers | Seed-change pair vs. cross-architecture pairs; explain high-agreement/low-transfer pairs and asymmetric pairs | Case analysis | H4, H5 |

### Decision rules (fixed in advance)

- **H1 / H2**: Spearman ρ over the **20 off-diagonal ordered pairs**, computed per (attack, ε).
  H1 is supported if ρ is positive and its 95% bootstrap CI excludes 0 in a majority of the six
  (attack, ε) cells. H2 is supported if agreement's ρ is materially below cosine's ρ with
  non-overlapping CIs. *Ambiguity flagged 2026-12-05, before any result was viewed: the rule
  does not say in how many cells the CIs must separate. Applied as for H1 — a majority (≥ 4) of
  the six cells, saturated cells unable to count as support.* **n = 20 is small** — every pair-level ρ MUST ship with a bootstrap CI, and
  the report MUST state the power limitation plainly rather than treating a point estimate as
  settled.
- **H3**: per-image ROC AUC with cosine as score and "transferred" as label, computed within pair
  then aggregated. H3 is supported if FGSM AUC exceeds PGD AUC at matched ε (all three ε; with one replicate there is nothing to aggregate across).
- **H4**: target-centering subtracts each target's mean incoming transfer success across sources,
  per (attack, ε). H4 is supported if |ρ| drops substantially after centering, and the report MUST
  quantify the share of variance attributable to the target main effect. *Ambiguity flagged
  2026-12-05, before any result was viewed: "substantially" has no threshold. The notebook prints
  the drop and variance share without an automatic verdict; the report MUST say the threshold was
  not pre-registered.*
- **H5**: compare `cnn_a ↔ cnn_a_s2` transfer against the distribution of cross-architecture pairs
  at matched (attack, ε). With one replicate there is a single seed-change pair (n = 1) — the report MUST present
  this as a controlled demonstration with an effect size, not a significance test.

Degenerate-regime guard: at ε = 0.3 on MNIST, attacks may saturate (near-100% success everywhere),
which destroys between-pair variance and makes correlations meaningless. If a cell saturates, it
MUST be reported as saturated and excluded from correlation claims with the reason stated — not
dropped quietly, and not read as evidence either way.

---

## 7. Deliverables

1. **Reproducible code** — training, attack, evaluation, analysis; the three notebooks, run in order, rerun everything.
2. **Transfer-success heatmaps** for FGSM and PGD, all budgets.
3. **Similarity table** — gradient cosine, sign agreement, clean prediction agreement, mean ± std.
4. **Correlation figure and table**, raw and target-centered.
5. **Technical report** covering positive *and* negative findings, with the H1–H5 verdicts stated
   against the pre-registered rules.

Every number, figure, and table in the report MUST be generated by committed code from committed
artifacts. Hand-typed, remembered, or estimated values in the report are forbidden. Each figure
carries a note with the git SHA of the run that produced it; numbers from a run whose `src/` was
dirty MUST NOT be reported.

---

## 8. Repository and architecture requirements

Sized for a class project (decision §10 #7): a few modules hold the logic that must be correct;
notebooks orchestrate, display, and record decisions.

### Layout

```
pyproject.toml / uv.lock      pinned deps
src/advtransfer/
  config.py                   every experiment constant; seed_for(), attack_seed()
  data.py                     MNIST 55k/5k split, fixed 2,000-image eval set
  models.py                   5 architectures, in-model normalization, input gradients, predict
  train.py                    training loop, validation gate, checkpoints
  attacks.py                  FGSM, PGD; ε-ball and range checks
  metrics.py                  per-image records, pair table, correlations, AUC, centering, H5
notebooks/
  01_train.ipynb              train, gate, clean-accuracy table
  02_attack.ipynb             attacks + measurements -> results/per_image.parquet, pairs.parquet
  03_analysis.ipynb           figures, tables, H1–H5 verdicts against §6
results/                      parquet records, CSV tables, figures/
checkpoints/<model>_r<k>.pt   weights + JSON record (seed, val/eval accuracy)
report/
```

### Rules

- **No magic numbers outside `config.py`.**
- **Logic lives in `src/`, not in notebooks.** Anything that defines a measurement (attack,
  denominator, metric, correlation) is a function in `src/advtransfer`; notebook cells only call,
  display, and apply the §6 decision rules visibly.
- **Compute and presentation are separate.** `02_attack` writes the per-image records; `03_analysis`
  reads only those, so regenerating a figure never re-runs attacks.
- **Attacks implemented directly in PyTorch**, source model only, ε-ball check always on.
- **No automated test suite** (§10 #7). Correctness checks that matter scientifically are kept as
  runtime checks instead: the ε-ball/[0,1] check on every adversarial batch, the gate raising
  `GateError`, eval-mode enforcement, and the sanity cells in `02_attack`.

---

## 9. Working agreement

How we build this, step by step:

- **Stepwise and verified.** Build one layer at a time — data, models, training, attacks, metrics,
  experiments, analysis, report. Each layer gets tests that pass before the next begins. Do not
  skip ahead to results.
- **Never fabricate or anticipate numbers.** No placeholder metrics, no "expected" values written
  as if measured, no filling a table from intuition. If a run has not executed, the result does
  not exist. Report failures with the actual output.
- **Pre-registration is binding.** Decision rules (§6) are not edited to fit observed data. Any
  post-hoc analysis is labelled exploratory and reported separately.
- **Negative results are the deliverable, not a problem to engineer around.** If gradient
  alignment is a weak predictor, that answers the research question. Do not tune, re-seed,
  re-subset, or add metrics in search of a stronger correlation.
- **Raise, don't silently resolve.** Where the proposal is ambiguous or a definition needs a
  judgment call, state the assumption in the commit and flag it, rather than embedding an
  unexamined choice in code.
- **Honest limitations.** n = 20 pairs, one dataset, five small models, no defenses. The report
  states these plainly. Claims MUST be sized to the evidence.
- **Git hygiene.** Small, focused commits with the layer and rationale in the message. Checkpoints,
  datasets, and large artifacts are git-ignored; records and figures backing the report are
  tracked or archived deliberately.

---

## 10. Decisions on record

Resolved on 2026-11-23 under "use your best judgement", and now binding. Each is reversible,
but reversing one is a scope change that invalidates affected results.

| # | Decision | Rationale |
|---|---|---|
| 1 | **15 training runs**: 3 replicates x 5 models, with `cnn_a_s2` drawing a distinct seed inside every replicate | Gives H5 three independent seed-change pairs rather than one. A single pair has no variance estimate and could not be distinguished from an outlier. |
| 2 | **Primary sign agreement = all-784-pixel strict equality**; non-zero-gradient variant computed as a robustness check | The FGSM perturbation is exactly `eps * sign(grad)`, so all-pixel agreement *is* the fraction of the attack vector two models share. Restricting to non-zero pixels would measure something the attack does not use. |
| 3 | **CPU default**, MPS available by flag for exploration only | Measured: ~11 s/epoch, ~14 min for all 15 training runs; the full PGD grid is comparable. Determinism costs almost nothing here, so there is no case for trading it away. |
| 4 | **Unconditional transfer success is primary** for H1-H4; conditional reported alongside | It is the quantity the threat model's success denominator defines, and the one an attacker actually experiences. Conditioning on source success changes the denominator per pair and would confound pair comparisons. |
| 5 | **`uv` with committed `uv.lock`** | Already installed; gives exact dependency pinning for the reproducibility claim. Resolved to torch 2.7.1 / torchvision 0.22.1 as the proposal specifies. |

| 7 | **Minimized to class-project scope (2026-12-05, author's request)**: 6 modules + 3 notebooks, no test suite, no run manifests, **1 replicate** | Keeps all five hypotheses and their rules. Replication is not required by the H1–H4 rules; the cost is H5 (n = 1), stated in the report. Supersedes #1. |
| 8 | **Fixed `ATTACK_BATCH_SIZE = 500`** for all attacks, gradients and predictions | Max-pool tie-breaking depends on batch size on CPU (see §5); fixed batching keeps every image on one path. |

Still open, not yet blocking:

6. **Report format** - LaTeX vs. Markdown->PDF, and whether a target venue style applies. Needed
   before the report layer, not before the experiment layers.

---

## 11. Current state

**Done (2026-12-05)** — code minimized per §10 #7: `config.py`, `data.py`, `models.py`, `train.py`,
`attacks.py`, `metrics.py`, and notebooks `01_train`, `02_attack`, `03_analysis`.

**Next**: verify a clean end-to-end run from a committed tree, then write the report (format still
open, §10 #6).
