# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

A single, self-contained teaching notebook, `pytorch_tensorflow_radar.ipynb`, that introduces PyTorch and TensorFlow by building a small 1-D CNN that classifies **synthetic radar pulses** from noisy complex baseband (I/Q) samples.

- Four classes: noise only, constant-frequency pulse, LFM (linear chirp), Barker-13 phase-coded pulse.
- Everything is built in PyTorch first; the last section rebuilds the same network in TensorFlow/Keras for comparison.
- Audience: engineers who know signal processing (matched filters, FIR, AGC, SNR) but are new to deep learning. Explanations lean on radar/DSP analogies on purpose.

There is no package, no tests, no `requirements.txt` and no git repository. The notebook *is* the project.

## Language

**Everything is in English**: notebook markdown, code comments, identifiers, printed output, plot labels, and the docs. Keep it that way for all new content.


## Notebook structure

| Cells | Section | Notes |
|---|---|---|
| 0 | Intro | What PyTorch/TensorFlow are; install instructions |
| 1 | Imports & seed | `torch.manual_seed(0)`, picks `cuda` if available |
| 2–3 | §1 Tensors | NumPy vs. torch tensor, `.to(device)` |
| 4–7 | §2 Autograd | Toy loss `(3w − 12)²`, manual gradient descent to w = 4 |
| 8–10 | §3 Data | `make_pulse`, `make_dataset`; 20 000 train / 6 000 test; example plots |
| 11–12 | §4 Model | `PulseNet`: 3× (Conv1d → BatchNorm1d → ReLU), stride 2, global avg pool, `Linear(64, 4)`. 44 196 params |
| 13–15 | §5 Training loop | Adam lr 1e-3, `EPOCHS=15`, `BATCH=128`, manual loop; overfitting note |
| 16–18 | §6 Evaluation | Accuracy vs. SNR (signal classes only), row-normalised confusion matrix |
| 19–21 | §7 TensorFlow | Same architecture in Keras; input transposed to `(N, 256, 2)`; skipped if TF not installed |
| 22 | Exercises | Suggested experiments for the reader |

Cells depend on each other in order (e.g. §7 reuses `X_tr`, `EPOCHS`, `BATCH`, `accuracy`). Always reason about the notebook as "Run All" from the top.

### Main names

| Name | What it is |
|---|---|
| `CLASSES` | `["Noise", "Constant freq.", "LFM", "Barker-13"]` |
| `make_pulse(cls, snr_db, rng)` | one example, float32 `(2, 256)` |
| `make_dataset(count, seed)` | returns `X, y, snr` |
| `X_tr, y_tr` / `X_te, y_te, snr_te` | train / test arrays |
| `PulseNet` (`.features`, `.head`) | the CNN: feature extractor + linear classifier |
| `loss_fn`, `opt` | cross-entropy loss, Adam optimizer |
| `accuracy`, `tf_accuracy` | final test accuracy (PyTorch / Keras) |
| `preds`, `edges`, `curve`, `cm` | test predictions, SNR bin edges, accuracy-vs-SNR curve, confusion matrix |

## Key technical facts

- **Signal model** (`make_pulse`): N = 256 complex samples, unit-power complex Gaussian noise. Pulse length L ∈ [130, 240], random start, random frequency offset ∈ [−0.15, 0.15] cycles/sample, random initial phase. LFM adds a quadratic phase with bandwidth B ∈ ±[0.1, 0.3]. Barker-13 multiplies by the 13-chip code stretched over L. Signal amplitude is `10**(snr_db/20)`. Each example is power-normalised, then stacked as a float32 `(2, 256)` array (I, Q).
- **SNR** is drawn uniformly from [−12, +12] dB. Class 0 (noise) gets an SNR value too, but it is meaningless and is excluded from the accuracy-vs-SNR curve.
- **Seeds**: train data seed 1, test data seed 2, plot examples seed 5, `torch.manual_seed(0)`, `tf.keras.utils.set_random_seed(0)`. Changing them changes every reported number in the markdown.
- **Layout**: PyTorch uses `(batch, channels, time)`; Keras uses `(batch, time, channels)` — hence `.transpose(0, 2, 1)` in §7.
- **The number of classes (4) is hard-coded** in several places: `Linear(64, 4)`, `layers.Dense(4)`, `rng.integers(0, 4, ...)`, `np.zeros((4, 4))`, the confusion-matrix loops. Adding a class means updating all of them (exercise 4 in the notebook mentions this).
- The whole dataset is moved to the device at once (no `DataLoader`); it fits easily in memory (~40 MB for train).

## Last recorded results (stored outputs, CPU run)

- PyTorch 2.15.0+cu132, Python 3.13 kernel, device `cpu`, training ≈ 36 s.
- PyTorch test accuracy 74.6 % overall; ≥ 97 % above 3 dB SNR; ~14 % at −12…−9 dB.
- TensorFlow test accuracy 70.7 % (single run; differences come from default init / BatchNorm momentum, not "which library is better").
- The markdown in cells 15, 18 and 21 quotes these numbers. **If you change the data, model, seeds or training settings, re-run the notebook and update the prose that quotes numbers**, or the text will contradict the outputs.

## Environment

The machine's default Python is 3.14 at `C:\Python314` with Jupyter, but **torch and tensorflow are not installed** there (the stored outputs came from a different environment). To execute the notebook, install the dependencies first (ask the user before installing):

```powershell
pip install torch numpy matplotlib jupyter
pip install tensorflow   # optional, only for section 7
```

Interactive:

```powershell
jupyter notebook pytorch_tensorflow_radar.ipynb
```

Headless (useful to verify edits end to end; overwrites stored outputs, so only do it when the user wants refreshed outputs):

```powershell
jupyter nbconvert --to notebook --execute --inplace pytorch_tensorflow_radar.ipynb
```

A full run takes roughly 1–2 minutes on CPU. On this Windows machine the console code page is cp1252; set `PYTHONIOENCODING=utf-8` when printing non-ASCII text from Python.

## Working rules for this repo

- Edit notebook cells with the `NotebookEdit` tool (or a careful JSON-aware script), never with raw text replacement on the `.ipynb` file.
- Keep the notebook pedagogical: short cells, one idea per cell, a markdown explanation before each code cell, radar/DSP analogies where they help.
- Prefer clarity over cleverness — no extra abstractions, helper modules or frameworks unless the user asks.
- Keep the TensorFlow section optional (the `try/except ImportError` guard must remain).
- Keep the PyTorch and Keras models architecturally identical (same layer count, widths, kernel sizes, strides, parameter count 44 196) so the comparison stays fair.
- Don't present a single-run accuracy difference as a conclusion; the notebook explicitly avoids that.
- The data is synthetic (no multipath, interference or receiver impairments). Don't claim real-world performance.
