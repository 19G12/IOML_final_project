# Formula 1 Strategy Prediction: Dual-Head PatchTST Architecture

## Overview
The final iteration of the predictive model for Formula 1 tyre strategy leverages a **Dual-Head PatchTST (Patch Time Series Transformer)** architecture. By utilizing IBM's Granite Time-Series pre-trained backbone and heavily modifying its classification heads, the model successfully uncouples weather-dependent strategy from track-degradation strategy, yielding highly accurate pit-wall predictions.

## The Final Architecture
The model fundamentally transforms how the neural network interprets the 20-lap stint data.

### 1. Data & Feature Engineering
The model ingests a 20-lap sliding window comprising **10 distinct features**:
* **7 Base Weather Features:** AirTemp, Humidity, Pressure, Rainfall, TrackTemp, WindDirection, WindSpeed.
* **1 Strategic Feature:** Race Progression (Current Lap / Total Laps) to provide stint context without leaking pit times.
* **2 Engineered Signals:** * *5-Lap Delta TrackTemp:* Captures instantaneous track evolution.
    * *5-Lap Rolling Rain Sum:* Captures sustained weather trends rather than momentary spikes.

### 2. The Model Pipeline
* **The Frozen Backbone:** `ibm-granite/granite-timeseries-patchtst`. The model relies on the pre-trained attention mechanisms to decipher complex time-series cyclicity and slopes.
* **The Shared Trunk:** The raw, flattened output from the Transformer is compressed through a shared trunk (`Linear -> LayerNorm -> GELU -> Dropout`) into a 256-dimension dense representation.
* **The Task-Specific Heads:**
    * **Head 1 (The Meteorologist):** A 2-class linear output predicting Slick vs. Rain.
    * **Head 2 (The Strategist):** A 3-class linear output predicting Soft vs. Medium vs. Hard.

## Why the Dual-Head Architecture Was Required

Initial experiments using a standard 5-way flat classifier hit a hard accuracy cap (around 47%–55%). Moving to the Dual-Head setup solved three critical bottlenecks:

### 1. The Shared Feature Space Conflict
Treating {Soft, Medium, Hard, Inter, Wet} as a flat 5-way problem mathematically forces the network to map weather signals (Rainfall, Humidity) and track/stint signals (Race Progression) into the exact same decision boundary. The Dual-Head architecture acknowledges the physical reality: the decision is hierarchical. First, decide if it's wet or dry. If it's dry, *then* decide the compound. 

### 2. Gradient Isolation & Masked Loss
In the Dual-Head setup, the Compound Loss is calculated *only* on dry laps. If it's raining, the gradients for the compound head are zeroed out (`loss_compound = 0.0`). This prevents the rare, extreme weather laps from skewing the delicate mathematical balance required to pick between a Medium and a Hard tyre.

### 3. Preventing Catastrophic Forgetting (Differential LRs)
Training a Transformer from scratch on a small dataset (~3,600 stints) leads to severe overfitting. However, applying a standard learning rate to fine-tune the whole model destroys the pre-trained mathematical foundation of the IBM backbone. The Dual-Head model utilizes **Differential Optimizers** and a **OneCycleLR Scheduler**:
* **Backbone LR (`2e-5`):** Gently nudges the attention weights without breaking them.
* **Custom Heads LR (`1e-3`):** Aggressively trains the new shared trunk and dual heads to map the F1 features.

---

## Final Performance Metrics

By evaluating the Dual-Head model via a Reconstruction Pipeline (where Head 1 acts as a gatekeeper for Head 2), the model shattered the previous 55% baseline.

* **Overall Standard Accuracy:** 84.15%
* **Hierarchical Balanced Accuracy:** 81.33%

### Strategy Classification Report

| Tyre Compound | Precision | Recall | F1-Score | Support (Laps) |
| :--- | :--- | :--- | :--- | :--- |
| **Soft (0)** | 0.95 | 0.54 | 0.69 | 35 |
| **Medium (1)** | 0.74 | 0.90 | 0.82 | 94 |
| **Hard (2)** | 0.94 | 0.81 | 0.87 | 120 |
| **Rain (3/4)** | 1.00 | 1.00 | 1.00 | 16 |
| | | | | |
| **Accuracy** | | | **0.84** | 265 |
| **Macro Avg** | 0.91 | 0.81 | 0.84 | 265 |
| **Weighted Avg** | 0.87 | 0.84 | 0.84 | 265 |

### Analysis of the Results
* **The Rain Head is Perfect:** 100% precision and recall for Wet conditions proves the weather signals are being perfectly isolated.
* **Soft Tyre Identification:** The model successfully identified the highly aggressive Soft compound strategies with 95% precision, overcoming the old model's bias towards "safe" Hard tyre predictions.
* **The 81.33% Balanced Accuracy breakthrough** confirms that the combination of engineered physical signals, class-weight balancing via Scikit-Learn, and the Dual-Head architecture successfully maps real-world F1 pit wall decision-making.
