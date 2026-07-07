# mtllab

A compact library of **multi-task learning (MTL)** loss-weighting and gradient-balancing
methods, exposed behind a single `WeightMethods` facade and a string-keyed `METHODS`
registry. Supervised experiments are provided for CelebA, Cityscapes, NYU-v2 and QM9.

This library is organized around two contributed frameworks for **loss-based** MTL —
**ECO** and **ADC** — each built on top of a broad set of established baselines. Both
frameworks share a common goal: recovering the *de-conflicting* capability of
gradient-based MTL (which resolves task conflicts by directly manipulating per-task
gradients) **without** paying its computational cost, i.e. while keeping the single
backward pass of loss-based optimization.

---

## ECO — Efficient Co-aligned Optimization

> *Efficient Co-aligned Optimization for Multi-Task Learning.*

### Motivation

Recent bi-level methods such as **ConsMTL** jointly optimize the shared backbone and the
task-specific heads, and achieve state-of-the-art results. A closer analysis shows that
their de-conflicting effect originates from the **geometric torsion** induced in the
task-specific parameters — an effect that relies on *explicit gradient information* and
therefore cannot be transferred to loss-based methods.

ECO reproduces a similar collaborative de-conflicting effect through **adaptive magnitude
modulation** instead of geometric torsion, so it stays purely loss-based and adds no extra
backward passes.

### Framework

ECO is a bi-level framework. The upper level optimizes the network parameters to minimize
a weighted loss (compatible with most existing loss-based objectives); the lower level
modulates them to maximize the correlation between the aggregated and the per-task
updates:

```
min_θ  Σ_i ω_i · ℓ_i(θ)      s.t.   θ* ∈ argmax_θ  Σ_i C(∇_θs ℓ_i , d)
```

Because loss-based methods cannot access distinct gradient directions, ECO introduces a
**co-aligned proxy** `ρ_i` — the Pearson correlation between each task's loss change and
the aggregated loss change — as a surrogate for the correlation function `C(·)`. Gradient
information is approximated purely from loss differences:

```
ρ_{i,t}   = Corr(Δℓ_{i,t}, ΔL_t) = cov(Δℓ_i, ΔL) / sqrt(var(Δℓ_i) · var(ΔL))
Δℓ_{i,t}  = log(ℓ_{i,t-1}) − log(ℓ_{i,t})
```

A first-order approximation folds the lower level into a single-level regularized
objective, unifying both updates into one gradient-descent pass:

```
F(θ) = L + ℓ_eco = Σ_i ω_i·ℓ_i  −  λ · Σ_i ρ_i
```

Here `L = Σ_i ω_i·ℓ_i` is provided by the chosen base method (LS, UW, FAMO, GO4Align),
and `λ` controls the strength of the co-alignment regularizer. A per-task history buffer
of size `N` stores loss differences under a FIFO policy; only the current step carries
gradient, so the overhead stays O(1). Setting `λ = 0` makes the correlation gradient
exactly zero, recovering the underlying base method.

`ρ_i > 0` when task `i` progresses in step with the global objective; the regularizer
raises an **effective pacing coefficient** on tasks whose progress lags behind the global
trend predicted by the historical correlation, strengthening their task-specific
absorption term and thereby mitigating conflict.

### Methods

| Key | Class | Base method | Description |
| --- | --- | --- | --- |
| `eco_ls` | `ECO_LS` | Linear scalarization | Co-aligned proxy on top of LS |
| `eco_uw` | `ECO_UW` | Uncertainty weighting | Co-aligned proxy on top of UW |
| `eco_famo` | `ECO_FAMO` | FAMO | Co-aligned proxy on top of FAMO |
| `eco_go4align` | `ECO_GO4ALIGN` | GO4Align | Co-aligned proxy on top of grouped alignment |

For `eco_go4align`, the upper level keeps GO4Align's adaptive grouping and risk-guided
weighting `ω_t^T G_t L̂(θ)`, while the lower level adds the `−λ·Σρ_i` co-alignment penalty
(paper Algorithm "ECO-GO4Align").

> **Citation.** *(ECO paper — add title / authors / venue / BibTeX here.)*

---

## ADC — Augmenting De-Conflicting

> *Augmenting De-Conflicting for Fast Multi-Task Learning.*

### Motivation

Loss-based methods mostly balance task *learning progress* and pay limited attention to
*gradient conflicts*. Even methods with an implicit de-conflicting mechanism (e.g. FAMO)
struggle, because they amortize their updates over time: they update the model with the
**previous** step's weights and only afterwards update the weights from the observed loss
change. This **lagging phenomenon** means conflicts of the current step are never
addressed — and can even be amplified at the next step.

ADC enhances existing loss-based methods from two complementary angles:

1. **Temporal Correlated De-Conflicting (TCD)** — restore the intrinsic de-conflicting
   capability by making the task-weight update *curvature-aware*.
2. **Instant Conflict Awareness** — inject a lightweight, gradient-free proxy for the
   task conflicts of the *current* step.

Both act only on the task-weight update, leaving the model-parameter update untouched.

### Framework

**Temporal Correlated De-Conflicting.** ADC replaces the plain gradient step on the task
logits `ξ` with **optimistic gradient descent (OGD)**, using the previous update to
approximate curvature and predict the next update, counteracting the lag:

```
ξ_{t+1} = ξ_t − β·( δ_t + γ₁·(δ_t − δ_{t-1}) )
```

**Instant Conflict Awareness.** Explicit gradients are unavailable, so ADC estimates
conflicts from the covariance of the log-loss changes over a sliding window of size `N`.
Only the negative (conflicting) pairwise covariances are kept:

```
p_{i,t} = Σ_{j≠i} min(0, C_{ij,t})
```

where `C_{ij,t}` is the covariance between the loss changes of tasks `i` and `j`.
Combining both components gives the complete ADC update (paper Eq. 10):

```
ξ_{t+1} = ξ_t − β·( δ_t + γ₁·(δ_t − δ_{t-1}) + γ₂·p_t )
```

**ADC-GO4Align.** GO4Align has no explicit `ξ` logits; instead ADC folds the same conflict
proxy into GO4Align's group indicator `γ_t` through an exponential transformation:

```
γ_t(θ) = P_t(θ_t) · Q_t(θ_{1:t}) · exp(γ₃ · p_t)
```

When there is no conflict, `p_t = 0` and `γ_t` reverts to plain GO4Align; under conflict
(`p_t < 0`) the exponential shrinks below 1, reducing the weights of contentious tasks and
suppressing their updates.

### Methods

| Key | Class | Base method | Description |
| --- | --- | --- | --- |
| `adc_famo` | `ADC_FAMO` | FAMO | Temporal (OGD) de-conflicting + covariance conflict proxy |
| `adc_go4align` | `ADC_GO4ALIGN` | GO4Align | Grouped alignment + exponential covariance conflict proxy |

### Paper symbols ↔ code / CLI arguments

The implementation names differ slightly from the paper's `γ₁ / γ₂` notation. The table
below maps the two so results stay reproducible:

| Component | Paper symbol | `ADC_FAMO` arg / CLI | `ADC_GO4ALIGN` arg / CLI |
| --- | --- | --- | --- |
| Temporal (OGD) strength | `γ₁` | `gamma2` / `--gamma2` | — (GO4Align uses the proxy only) |
| Conflict-proxy strength | `γ₂` (FAMO) / `γ₃` (GO4Align, Eq. 3) | `gamma3` / `--gamma3` | `gamma3` / `--go4align_gamma3` |
| History window size | `N` | `cov_history_size` / `--cov_history_size` | `cov_history_size` / `--go4align_history_size` |

> **Citation.** *(ADC paper — add title / authors / venue / BibTeX here.)*

---

## Baseline methods

All methods live in [`methods/weight_methods.py`](methods/weight_methods.py) and are
selected by their registry key.

| Key | Class | Description |
| --- | --- | --- |
| `stl` | `STL` | Single-task learning baseline |
| `ls` | `LinearScalarization` | Uniform linear scalarization |
| `uw` | `Uncertainty` | Uncertainty weighting |
| `scaleinvls` | `ScaleInvariantLinearScalarization` | Scale-invariant linear scalarization |
| `rlw` | `RLW` | Random loss weighting |
| `dwa` | `DynamicWeightAverage` | Dynamic weight average |
| `pcgrad` | `PCGrad` | Projecting conflicting gradients |
| `mgda` | `MGDA` | Multiple-gradient descent algorithm |
| `graddrop` | `GradDrop` | Gradient dropping |
| `log_mgda` | `LOG_MGDA` | MGDA in log space |
| `cagrad` | `CAGrad` | Conflict-averse gradient descent |
| `log_cagrad` | `LOG_CAGrad` | CAGrad in log space |
| `imtl` | `IMTLG` | Impartial MTL (gradient variant) |
| `log_imtl` | `LOG_IMTLG` | Impartial MTL in log space |
| `nashmtl` | `NashMTL` | Nash bargaining MTL |
| `famo` | `FAMO` | Fast adaptive multitask optimization |
| `fairgrad` | `FairGrad` | Fair resource allocation in MTL |
| `consmtl` | `ConsMTL` | Consistent MTL|
| `cons_city` | `ConsMTLCity` | Consistent MTL (Cityscapes-specific clipping) |
| `go4align` | `GO4ALIGN` | Grouped task alignment |

## Usage

```python
import torch
from methods.weight_methods import WeightMethods

# ECO example:  eco_ls / eco_uw / eco_famo / eco_go4align
# ADC example:  adc_famo / adc_go4align
weight_method = WeightMethods(method="eco_go4align", n_tasks=3, device=torch.device("cuda"))

# inside the training loop:
loss, extra = weight_method.backward(
    losses=losses,                                  # tensor of per-task losses
    shared_parameters=list(model.shared_parameters()),
    task_specific_parameters=list(model.task_specific_parameters()),
    last_shared_parameters=list(model.last_shared_parameters()),
    representation=representation,
)
optimizer.step()

# FAMO-family methods (famo, adc_famo, eco_famo) additionally need a post-step
# update with the freshly recomputed losses. ECO/ADC GO4Align variants keep their
# history internally and do NOT need this call.
if args.method in ("famo", "adc_famo", "eco_famo"):
    weight_method.method.update(new_losses.detach())
```

## Setup

```bash
conda create -n mtllab python=3.9
conda activate mtllab
python -m pip install torch torchvision
python -m pip install -e .
```

## Experiments

Four supervised benchmarks are evaluated:

- **Image classification** — [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (40 tasks)
- **Regression** — QM9 (11 tasks, downloaded automatically via PyTorch Geometric)
- **Dense prediction** — [NYU-v2](https://github.com/lorenmt/mtan) (3 tasks) and [Cityscapes](https://github.com/lorenmt/mtan) (2 tasks)

The dataset by default should be placed under `experiments/EXP_NAME/dataset/`, where
`EXP_NAME` is one of `{celeba, cityscapes, nyuv2, quantum_chemistry}`. To run an
experiment:

```bash
cd experiments/EXP_NAME
sh run.sh
```

Edit `run.sh` (or pass CLI flags) to choose the `--method` and its hyper-parameters. The
key ECO/ADC hyper-parameters are:

**ECO** (`eco_ls`, `eco_uw`, `eco_famo`, `eco_go4align`):

- `--consmtl_lambda` — co-alignment regularization strength `λ`
- `--cov_history_size` — correlation history window `N` (`--go4align_history_size` for `eco_go4align`)

**ADC** (`adc_famo`, `adc_go4align`):

- `--gamma2` — temporal (OGD) de-conflicting strength `γ₁` (`adc_famo` only)
- `--gamma3` / `--go4align_gamma3` — conflict-proxy (covariance-penalty) strength
- `--cov_history_size` / `--go4align_history_size` — covariance history window `N`

Shared GO4Align controls (`go4align`, `adc_go4align`, `eco_go4align`):

- `--num_groups` — number of task groups for K-means clustering
- `--go4align_robust_step_size` — robust step size for risk-guided weighting

The full list of arguments is defined in [`experiments/utils.py`](experiments/utils.py).

## Acknowledgements

The MTL library structure follows [Nash-MTL](https://github.com/AvivNavon/nash-mtl),
[FAMO](https://github.com/Cranial-XIX/FAMO) and
[FairGrad](https://github.com/OptMN-Lab/fairgrad).
