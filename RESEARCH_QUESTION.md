# The Research Question, Explained

A plain-language companion to `CLAUDE.md`. That file is the binding contract — exact
definitions, pre-registered decision rules, MUST/MUST NOT constraints. This file explains
*why* the project is built the way it is, and is the right thing to read first.

---

## 1. The practical scenario

An **adversarial example** is an image with a small perturbation added that causes a
classifier to misclassify it. Here the perturbation budget is `‖δ‖∞ ≤ ε` with
ε ∈ {0.1, 0.2, 0.3} in `[0,1]` pixel space: every pixel may move by at most 10%, 20%, or
30% of the full black-to-white range.

To construct one you normally need the model's **gradients**. The question you ask is:
*which direction in pixel space most increases this model's loss?* That direction is
`∇ₓL`. FGSM, the simplest attack, takes a single step along it:

```
δ = ε · sign(∇ₓ L(f(x), y))
```

But a real attacker usually cannot see the model they want to fool — no weights, no
gradients, sometimes not even query access. So they work indirectly:

1. Train **their own** model on similar data — the **source**
2. Craft adversarial examples against it, where they have full white-box gradient access
3. Send those examples to the **target** they cannot inspect, and hope

Step 3 succeeding is called **transfer**. It is the reason black-box attacks are a
practical threat rather than a theoretical curiosity.

## 2. The puzzle

Transfer rates are wildly inconsistent, and hard to predict in advance. Two MNIST models
that both reach 98% accuracy — equally competent at the actual task — can share almost
**no** adversarial vulnerability: attacks crafted on one bounce harmlessly off the other.
Other pairs transfer at high rates.

So the question is: **what property of a *pair* of models determines whether attacks move
between them?**

Note that this is a question about a *relationship*, not about a model. "How robust is
model X?" is a different and far more studied question.

## 3. The question under test

> To what extent does **input-gradient alignment** between two independently trained
> classifiers predict black-box adversarial transfer between them, and what does it fail
> to explain?

The intuition is clean. An attack is a **direction in pixel space**. If two models' loss
gradients at the same image point the same way, the direction that breaks one should also
break the other. Measure that with cosine similarity between the two gradient vectors,
flattened to 784 numbers for a 28×28 image:

```
cos(g_s(x), g_t(x))      where   g_m(x) = ∇ₓ L(f_m(x), y)
```

Cosine near 1 means the two models "see" the image's vulnerability the same way. Near 0
means they do not.

## 4. Why the second clause is the interesting half

"…and what does it fail to explain" is not a hedge. It carries the real contribution, for
a specific structural reason:

> **Gradient cosine is symmetric. Transfer is not.**

`cos(g_s, g_t) = cos(g_t, g_s)` always, as a matter of arithmetic. But transfer success
from A→B can be far higher than from B→A. Some models are simply **fragile targets**:
nearly everything fools them, regardless of where the attack originated. Others are hard
to hit from any direction.

This means a symmetric metric **cannot possibly** account for asymmetric transfer — not
because it is a poor metric, but by construction. If much of the variation in the 5×5
transfer matrix is "some targets are soft," then gradient cosine is explaining the wrong
thing, and the honest answer involves a property of *one* model rather than of the pair.

That is H4, and its test is simple: compute the correlation, then subtract each target's
mean incoming transfer rate — removing the "this target is easy to fool" effect — and
recompute. If the correlation collapses, the original figure was largely target
vulnerability dressed up as pair similarity.

## 5. The five hypotheses

| ID | Claim | Why it is in the study |
|----|-------|------------------------|
| **H1** | Higher gradient cosine ⇒ higher transfer success | The central claim. Aligned gradients mean a shared attack direction. |
| **H2** | Clean prediction agreement is a *weak* predictor | A deliberate strawman. Every model here is ~98% accurate, so any two agree on ~98% of images — a **ceiling effect** that leaves almost no variance to correlate with anything. Including it is what makes H1's result meaningful by contrast. |
| **H3** | Cosine predicts FGSM transfer better than PGD transfer | FGSM *is* the gradient — one step of `ε·sign(g)`. PGD takes 40 steps and wanders to some far corner of the ε-ball, ending at a point only loosely related to the original gradient. Gradient alignment at the clean image should therefore predict FGSM better. |
| **H4** | Much of the variance is *target vulnerability*, which no symmetric metric can capture | The asymmetry argument in §4. |
| **H5** | Same-architecture / different-seed pairs transfer far more than cross-architecture pairs | Separates "how much does architecture matter?" from "how much does the random seed matter?" |

Every hypothesis has exactly one **pre-registered decision rule**, fixed before any number
was produced (`CLAUDE.md` §6). The rules are not revised to fit observed data.

## 6. Why these five models

Each varies **one thing** relative to `cnn_a`:

| model | architecture | what it isolates |
|---|---|---|
| `cnn_a` | 2 × conv3×3 + max-pool + dense head | reference point |
| `cnn_a_s2` | **identical to `cnn_a`** | the random seed, and nothing else (H5) |
| `cnn_b` | 3 × conv5×5, batch norm, global avg pool | architectural distance |
| `lenet` | LeNet-5 style, tanh + average pooling | gradient *smoothness* — ReLU nets are piecewise linear, so their input gradient is locally constant; tanh nets are not |
| `mlp` | 784-512-256-10, ReLU | maximum architectural distance — no convolution, no spatial inductive bias |

`cnn_a` and `cnn_a_s2` share a single class in code. That is what makes H5 a controlled
experiment: if they differed in any other respect, the comparison would mean nothing.
Duplicating the class is forbidden for exactly this reason.

**One known blemish:** `cnn_b` changes three things at once — kernel size, batch
normalization, and the pooling head. Its behaviour therefore cannot be attributed to any
single factor. The stretch-goal batch-norm ablation is what would separate them.

## 7. What a finished answer looks like

- A **5×5 transfer matrix** for each of 2 attacks × 3 budgets (diagonal = white-box attack
  success, excluded from every correlation)
- **Three similarity metrics** per pair: gradient cosine, sign agreement, clean prediction
  agreement
- **Correlation analysis** over the **20 off-diagonal ordered pairs**, raw and
  target-centered, with bootstrap confidence intervals
- **Per-image analysis**: within a pair, does an individual image's gradient cosine predict
  whether that image transfers? (ROC AUC)
- A technical report stating the H1–H5 verdicts against the pre-registered rules

### The result is a measurement either way

If gradient cosine turns out to be a poor predictor, **that is the finding** — it says the
field's intuitive explanation for transfer is incomplete. The project is built so that
careful measurement cannot lose; only sloppy measurement can. This is why the decision
rules were fixed in advance, and why negative results are required to be reported with
equal prominence.

### Known limits, stated upfront

- **n = 20 ordered pairs** is a small sample, so every correlation ships with a bootstrap
  CI and the report states the power limitation plainly
- One dataset (MNIST), five small models, no defenses
- At ε = 0.3 the attacks may **saturate** near 100% everywhere, destroying the
  between-pair variance the correlations depend on. A saturated cell is reported as
  saturated and excluded from correlation claims — not dropped quietly, and not read as
  evidence either way

## 8. The threat model in one table

| Element | Definition |
|---|---|
| Attacker goal | Untargeted misclassification by the target |
| Attacker knowledge | Full white-box access to a **source** model trained on the same data distribution. **No** access to target parameters, gradients, or query outputs |
| Permitted modification | Additive δ with `‖δ‖∞ ≤ ε` in `[0,1]` pixel space, clipped to `[0,1]` |
| Budgets | ε ∈ {0.1, 0.2, 0.3} |
| FGSM | 1 step, `δ = ε · sign(∇ₓL)` |
| PGD | 40 steps, step size 2.5ε/40, uniform random start, projected to the ε-ball and `[0,1]` each step |
| Defender | None. Targets are standard, undefended classifiers |
| Success denominator | Images that **both** source and target classify correctly on clean input. Images already misclassified never count as successes |

Two consequences worth internalising:

1. **The target is never touched during attack generation.** Any code path where target
   parameters, gradients, or logits influence δ is a threat-model violation — a correctness
   bug, not a modelling choice. There is a test that guards this.
2. **ε is in pixel units**, so input normalization lives inside each model rather than in
   the dataset transform. Otherwise the same nominal ε would mean a physically different
   perturbation for every model, and the transfer matrix would be uninterpretable.

## 9. Where to look next

| For | Read |
|---|---|
| Exact definitions, decision rules, constraints | `CLAUDE.md` |
| Experiment constants (ε, steps, seeds, gate) | `src/advtransfer/config.py` |
| The original proposal | `Johnson Boateng Obeng - CMSC 691 Project Proposal.pdf` |

---

*Companion to `CLAUDE.md`. Where the two disagree, `CLAUDE.md` is authoritative.*
