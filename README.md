# Dual-Head PatchTST for Formula 1 Tyre / Pit Strategy Prediction

Notebook: [PatchTST_1.ipynb](PatchTST_1.ipynb)
Results write-up: [patchTST.md](patchTST.md)

Given the last **20 laps** of weather and race-context telemetry, the model predicts **which tyre compound the driver will be on next lap** — Soft, Medium, Hard, or a Wet-weather tyre. It does this by fine-tuning IBM's pre-trained PatchTST time-series transformer with a custom **hierarchical dual-head** classifier on top.

---

## 1. Background: what PatchTST is

PatchTST ("A Time Series is Worth 64 Words", Nie et al., ICLR 2023) adapts the vision-transformer recipe to multivariate time series. Two ideas carry the whole design:

**Patching.** Instead of feeding the transformer one token per timestep, the series is cut into short sub-sequences ("patches") of length `patch_length`, taken every `stride` steps. Each patch is linearly projected into a `d_model` embedding and becomes one token. This gives three things at once: each token carries *local* temporal shape (a slope, a spike) rather than a single scalar; the sequence length seen by attention drops by roughly a factor of the stride, so the O(n²) attention cost collapses; and a longer lookback becomes affordable.

**Channel independence.** A multivariate series with `C` variables is *not* mixed at the input. Every channel is patched and passed through the **same shared transformer weights** as its own univariate sequence. Cross-channel interaction is deferred to the head that sits on top of the flattened output. This is a strong regularizer on small datasets and is a large part of why PatchTST generalizes better than channel-mixing transformers.

The backbone also uses per-instance reversible normalization (RevIN) to absorb distribution shift, and it can be pre-trained with masked patch reconstruction — which is exactly what `ibm-granite/granite-timeseries-patchtst` provides: a general-purpose time-series encoder pre-trained on large multi-domain corpora, published as a Hugging Face `PatchTSTModel` (encoder only, no task head).

So PatchTST here is used as a **frozen-ish feature extractor for time series**, the same way a pre-trained ResNet or BERT would be used — the pre-trained attention already knows how to read cyclicity, trends and slopes; the notebook only has to teach it what F1 tyre decisions look like.

---

## 2. Data pipeline

Source arrays `gru_data_{year}.npy` for **2021–2025** are concatenated into one `(races, laps, features)` tensor. Padding rows are dropped via the sentinel `-1` in the label column, and missing weather values (also `-1`) are healed with forward-fill then back-fill per race.

Each training sample is a **20-lap sliding window with 10 channels** (see `extract_windows_hier_v2`):

| # | Channel | Source |
|---|---------|--------|
| 1–7 | AirTemp, Humidity, Pressure, Rainfall, TrackTemp, WindDirection, WindSpeed | raw weather |
| 8 | **Race progression** = `lap_number / total_laps` | engineered |
| 9 | **5-lap ΔTrackTemp** = `T[i] − T[i−5]` | engineered |
| 10 | **5-lap rolling rain sum** = `Σ rain[i−4 … i]` | engineered |

The target is the compound on lap `t + 20`, i.e. strictly outside the window. Channel 8 gives stint context (early / mid / late race) without leaking actual pit-stop timing; channels 9–10 hand the model instantaneous track evolution and *sustained* rain (rather than a one-lap spike) as explicit physical signals instead of asking attention to derive them from 3.6k stints.

### Hierarchical label split

`make_hierarchical_labels` turns the flat 5-class label {0 Soft, 1 Medium, 2 Hard, 3 Inter, 4 Wet} into two targets:

- `y_family` — 0 = slick, 1 = wet (always defined)
- `y_slick` — 0/1/2 on dry laps, **`-1` on wet laps** (an ignore marker)
- `y_wet` — computed but unused by the current model

Split is an 80/20 `train_test_split` stratified on `y_family`, `random_state=42`.

---

## 3. Architecture

```
x : (B, 20, 10)                        [batch, context_length, channels]
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ PatchTSTModel — ibm-granite/granite-timeseries-patchtst │
│ each of the 10 channels patched independently:          │
│ patch_length=4, stride=2  →  9 patches per channel      │
└─────────────────────────────────────────────────────────┘
        │ last_hidden_state : (B, 10, 9, d_model)
        ▼
   .flatten(1)                          → (B, flat_dim)   [10 × 9 × d_model]
        │
        ▼
┌── SHARED TRUNK ─────────────────┐
│ Linear(flat_dim, 256)           │
│ LayerNorm(256)                  │
│ GELU()                          │
│ Dropout(0.2)                    │
└─────────────────────────────────┘
        │ (B, 256)
        ├──────────────────────────────┐
        ▼                              ▼
  WEATHER HEAD                   COMPOUND HEAD
  Linear(256, 2)                 Linear(256, 64) → GELU → Dropout(0.1) → Linear(64, 3)
        │                              │
   (B, 2)                         (B, 3)
   0 Slick / 1 Rain               0 Soft / 1 Medium / 2 Hard
```

`flat_dim` is not hard-coded — the constructor runs a dummy `(1, 20, 10)` tensor through the backbone under `no_grad` and reads the resulting flattened width, so patch/stride/channel changes don't break the trunk.

---

## 4. Modifications made to stock PatchTST

**a. Re-shaped input geometry.** The Granite checkpoint's config is loaded and then overridden: `num_input_channels=10`, `context_length=20`, `patch_length=4`, `stride=2`, `dropout=0.1`, `path_dropout=0.05`, loaded with `ignore_mismatched_sizes=True`. The default checkpoint expects far longer contexts and different channel counts; a 20-lap F1 stint needs short patches with 50% overlap (9 tokens per channel) so that lap-to-lap transitions aren't smeared over one token.

**b. Classification instead of forecasting.** Stock PatchTST is a forecaster (`PatchTSTForPrediction`). Here only the encoder (`PatchTSTModel`) is kept and the prediction head is discarded; the encoder output is flattened and routed into custom classifier heads. Flattening across channels *and* patches is what restores cross-channel mixing that channel independence deliberately withheld.

**c. Dual hierarchical heads instead of one 5-way softmax.** A flat 5-way classifier forces weather signals (rain, humidity) and degradation signals (race progression, ΔTrackTemp) into one decision boundary and stalled at ~47–55% accuracy. The real pit-wall decision is a tree: *is it wet?* → if dry, *which compound?* The two heads model exactly that, sharing a 256-d trunk so both tasks still benefit from one representation.

**d. Masked loss / gradient isolation.** Total loss = `weather_loss + compound_loss`, where the compound term is computed **only on the dry laps of a batch** (`slick_mask = y_slick != -1`); if a batch is all-wet, the compound loss is a constant `0.0` with no grad. Wet laps therefore never push gradients into the Soft/Medium/Hard boundary.

**e. Class-balanced losses.** Both heads use `CrossEntropyLoss` with scikit-learn `compute_class_weight("balanced", …)` weights — computed on `y_family` for the weather head and on dry-only labels for the compound head. This counters the heavy Hard/Medium skew that previously biased the model toward "safe" predictions.

**f. Differential learning rates + OneCycleLR.** Two AdamW parameter groups: backbone at `2e-5`, trunk + heads at `1e-3`, `weight_decay=1e-2`, wrapped in `OneCycleLR(max_lr=[2e-5, 1e-3], pct_start=0.3)` over 50 epochs. The pre-trained attention is nudged, not overwritten (avoiding catastrophic forgetting on only ~3.6k stints), while the randomly-initialized heads train aggressively.
> Note: the notebook's prose calls the backbone "frozen", but it is *not* `requires_grad_(False)` — it is included in the optimizer and fine-tuned at the low `2e-5` rate. "Frozen" here means "barely moved", not literally detached.

**g. Checkpointing on the hard metric.** Best-model selection uses **validation slick accuracy**, not overall accuracy — overall accuracy is inflated by the easy, near-separable rain class.

**h. Reconstruction ("elimination gate") inference.** At evaluation the two heads are recombined into the original label space: if the weather head says rain → predict class 3; otherwise take the compound head's argmax. Ground truth is reconstructed the same way (Inter and Wet collapsed into a single class 3). Metrics reported are standard accuracy, balanced accuracy, a per-class classification report, and a confusion matrix.

---

## 5. Training configuration

| Item | Value |
|---|---|
| Lookback window | 20 laps |
| Input channels | 10 |
| Patch length / stride | 4 / 2 (9 patches per channel) |
| Batch size | 32 |
| Epochs | 50 |
| Optimizer | AdamW, `wd=1e-2`, two param groups |
| LR | backbone `2e-5`, heads `1e-3` |
| Scheduler | OneCycleLR, `pct_start=0.3` |
| Loss | class-weighted CE (weather) + masked class-weighted CE (compound) |
| Checkpoint criterion | best validation slick accuracy |
| Best weights | `/content/best_dual_head_model.pth` |

---

## 6. Results

| Metric | Value |
|---|---|
| Overall standard accuracy | **84.15%** |
| Hierarchical balanced accuracy | **81.33%** |
| Prior flat 5-way baseline | ~47–55% |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Soft (0) | 0.95 | 0.54 | 0.69 | 35 |
| Medium (1) | 0.74 | 0.90 | 0.82 | 94 |
| Hard (2) | 0.94 | 0.81 | 0.87 | 120 |
| Rain (3/4) | 1.00 | 1.00 | 1.00 | 16 |
| **Weighted avg** | 0.87 | 0.84 | 0.84 | 265 |

The rain head is perfectly separable, confirming the weather signals are cleanly isolated by the split. Soft is high-precision but low-recall — the model rarely calls a Soft stint, but is almost always right when it does; remaining error is concentrated in the Soft↔Medium boundary.

---

## 7. Running it

The notebook is written for Google Colab: it reads `gru_data_{year}.npy` from `/content/` and writes the checkpoint there. To run elsewhere, change `PROJECT_DIR` in cell 2 and the two `/content/best_dual_head_model.pth` paths in the training and evaluation cells.

Requirements: `torch`, `transformers` (for `PatchTSTConfig` / `PatchTSTModel`), `numpy`, `pandas`, `scikit-learn`, `tqdm`, `matplotlib`, `seaborn`. A GPU is optional — the code falls back to CPU — but 50 epochs of transformer fine-tuning on CPU is slow.

Cells run top to bottom: load data → window/feature-engineer → hierarchical labels → build model → dataloaders → optimizer/scheduler → class weights → train → evaluate.

### Known caveats

- **Window-level split.** `train_test_split` shuffles overlapping 20-lap windows, so windows from the same race land in both train and test. Reported accuracy is therefore optimistic as an estimate of generalization to *unseen races*; a group split on `tracks`/`years` (both are already returned by the extractor but currently unused) would be the stricter evaluation.
- **No input scaling** is applied outside the backbone's own instance normalization; raw Pressure and WindDirection magnitudes differ by orders of magnitude from Rainfall.
- **`y_wet` is unused** — Intermediate vs. full Wet is never distinguished, so class 3 means "some wet tyre".
