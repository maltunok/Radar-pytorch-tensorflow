# Learning PyTorch and TensorFlow by Classifying Radar Pulses

A hands-on Jupyter notebook that teaches the core ideas behind **PyTorch** and **TensorFlow** through one concrete engineering problem: looking at a short burst of noisy radar I/Q samples and deciding **what kind of pulse (if any) is in it**.

---

## Table of contents

1. [Who is this for?](#who-is-this-for)
2. [What you will learn](#what-you-will-learn)
3. [The problem](#the-problem)
4. [Quick start](#quick-start)
5. [Walkthrough of the notebook](#walkthrough-of-the-notebook)
6. [Results](#results)
7. [PyTorch vs. TensorFlow: what actually differs](#pytorch-vs-tensorflow-what-actually-differs)
8. [Exercises](#exercises)
9. [Limitations](#limitations)
10. [Project layout](#project-layout)

---

## Who is this for?

Engineers and students who are comfortable with **signal processing** — complex baseband, SNR, FIR filters, matched filtering — but are new to **deep learning frameworks**. The explanations deliberately map neural-network concepts onto familiar DSP ideas:

| Deep-learning concept | DSP / radar analogy used in the notebook |
|---|---|
| `Conv1d` layer | A bank of FIR filters whose taps are *learned* from data, instead of derived from the waveform as in a matched filter |
| `stride=2` | Decimation by 2 |
| `BatchNorm` | Level normalisation, similar in spirit to AGC |
| `ReLU` nonlinearity | Without it, all stacked filters would collapse into one equivalent linear filter |
| Global average pooling | Averaging over time so the pulse's arrival time no longer matters |

## What you will learn

Both PyTorch and TensorFlow essentially provide three things, and the notebook introduces each in turn:

1. **Tensors** – NumPy-like arrays that can live on a GPU.
2. **Automatic differentiation (autograd)** – the library computes the gradient of the loss with respect to every parameter for you.
3. **Ready-made building blocks** – layers, loss functions and optimisers.

By the end you will have written a complete training loop in PyTorch by hand, evaluated the model in a meaningful (SNR-dependent) way, and rebuilt the same network in Keras.

## The problem

Each example is **256 complex I/Q samples**. There are four classes:

| Class | Name in `CLASSES` | Description |
|---|---|---|
| 0 | `Noise` | Complex white Gaussian noise only, no pulse |
| 1 | `Constant freq.` | A plain sinusoidal pulse with a random frequency offset |
| 2 | `LFM` | A linear frequency-modulated pulse (chirp), up- or down-sweep |
| 3 | `Barker-13` | A pulse phase-coded with the 13-chip Barker sequence (0°/180° flips) |

To keep the network from taking shortcuts, almost everything is randomised per example:

| Parameter | Range |
|---|---|
| Pulse length `L` | 130 – 240 samples |
| Pulse start | anywhere the pulse still fits in 256 samples |
| Frequency offset | −0.15 … +0.15 cycles/sample |
| Initial phase | 0 … 2π |
| LFM sweep bandwidth | ±(0.1 … 0.3) cycles/sample over the pulse |
| SNR | −12 … +12 dB (uniform) |

The noise has unit power, the pulse amplitude is `10^(SNR/20)`, and each example is normalised to unit average power afterwards (so overall signal level cannot be used as a cheat). The network receives the real and imaginary parts as **two input channels**, so a batch has shape `(batch, 2, 256)`.

- Training set: **20 000** examples (seed 1)
- Test set: **6 000** examples (seed 2), never seen during training

## Quick start

### Requirements

- Python 3.10+ (the stored outputs were produced with Python 3.14)
- PyTorch, NumPy, Matplotlib, Jupyter
- TensorFlow (optional – only needed for the final section)

### Install

```powershell
pip install torch numpy matplotlib jupyter
```

For a GPU build of PyTorch, get the exact install command for your CUDA version from <https://pytorch.org>.

Optional, for section 7:

```powershell
pip install tensorflow
```

### Run

```powershell
jupyter notebook pytorch_tensorflow_radar.ipynb
```

Then use **Run All**. Cells must run top-to-bottom because later sections reuse data and variables from earlier ones. On a CPU the PyTorch training takes about 35–40 seconds; the whole notebook runs in a couple of minutes. A CUDA GPU is used automatically if available.

To execute the notebook without opening a browser (this overwrites the stored outputs):

```powershell
jupyter nbconvert --to notebook --execute --inplace pytorch_tensorflow_radar.ipynb
```

## Walkthrough of the notebook

### Setup
Imports NumPy, Matplotlib and PyTorch, fixes the random seed (`torch.manual_seed(0)`) and selects `cuda` if a GPU is available, otherwise `cpu`.

### §1 Tensors: arrays that can move to a GPU
Shows that a `torch.tensor` behaves just like a NumPy array (`t * 2 + 1`), with one addition: `.to(device)` moves the data to the GPU, and subsequent operations run there.

### §2 Autograd: the real trick
Learning is the question *"which direction should I nudge each parameter to reduce the error?"* — and the answer is the derivative.

- A toy loss `(3w − 12)²` is defined. By hand, its derivative at `w = 1` is `2·(3·1 − 12)·3 = −54`.
- Setting `requires_grad=True` and calling `.backward()` makes PyTorch compute exactly `−54` on its own.
- A 10-step gradient-descent loop (`w -= 0.03 * w.grad`) then drives `w` from 1 to ≈ 4.0, the correct answer (4 · 3 = 12). It also shows why `w.grad.zero_()` is needed: gradients accumulate otherwise.

The point: **training a neural network is exactly this**, just with tens of thousands of parameters instead of one — which is why you want a library to compute the derivatives.

### §3 Data: synthetic radar pulses
Defines:

- `make_pulse(cls, snr_db, rng)` – generates one example of a given class at a given SNR and returns a `float32` array of shape `(2, 256)`.
- `make_dataset(count, seed)` – generates `count` random examples (random class and SNR) with the given `seed`, returning `X`, labels `y`, and the per-example SNR.

A 2 × 4 plot shows the I channel of each class at +12 dB (pulse clearly visible) and −3 dB (pulse largely buried in noise).

### §4 Model: the network

```text
Input (batch, 2, 256)                          I and Q channels
 → Conv1d(2→32,  k=7, stride 2) → BatchNorm → ReLU     (batch, 32, 128)
 → Conv1d(32→64, k=7, stride 2) → BatchNorm → ReLU     (batch, 64,  64)
 → Conv1d(64→64, k=7, stride 2) → BatchNorm → ReLU     (batch, 64,  32)
 → AdaptiveAvgPool1d(1) → Flatten                      (batch, 64)
 → Linear(64→4)                                        (batch, 4)  class scores (logits)
```

**44 196 trainable parameters.** The class is called `PulseNet`; its feature extractor is `features` and its classifier head is `head`.

### §5 Training loop
Adam optimiser (learning rate 1e-3), cross-entropy loss, **15 epochs**, batch size **128**. The whole dataset sits on the device as one tensor and is shuffled each epoch with `torch.randperm`.

The heart of the notebook is the five-line PyTorch training step — the one pattern worth memorising:

```python
pred = model(x)          # 1) predict
loss = loss_fn(pred, y)  # 2) how wrong were we?
opt.zero_grad()          # 3) clear old gradients
loss.backward()          # 4) compute new gradients
opt.step()               # 5) update parameters
```

After each epoch the model is switched to `eval()` mode and test accuracy is measured under `torch.no_grad()`.

The notebook then points out **overfitting**: in the last epochs the training loss keeps falling while test accuracy stalls — the network has started memorising training examples instead of learning the general rule. The simplest remedy is more data.

### §6 Evaluation: at what SNR does it work?
A single accuracy number is misleading for a detection/classification problem; what matters is how performance degrades as SNR drops. This section produces:

1. **Accuracy vs. SNR** in 3 dB bins from −12 to +12 dB. The noise class is excluded because it has no meaningful SNR.
2. A **row-normalised confusion matrix** (rows = true class, columns = predicted class).

### §7 The same network in TensorFlow
The identical architecture is rebuilt with **Keras** (`Conv1D`, `BatchNormalization`, `ReLU`, `GlobalAveragePooling1D`, `Dense(4)`), compiled with Adam and `SparseCategoricalCrossentropy(from_logits=True)`, and trained with `fit()` for the same epochs and batch size. The parameter count matches exactly (44 196).

One practical trap is highlighted: **PyTorch expects `(batch, channels, time)`, Keras expects `(batch, time, channels)`**, so the data is transposed with `.transpose(0, 2, 1)`.

If TensorFlow is not installed, this cell prints a message and skips itself.

## Results

Numbers from the stored notebook outputs (single run, CPU, Python 3.14, PyTorch 2.15.0+cpu, TensorFlow 2.22.0):

### PyTorch training progress

| Epoch | Train loss | Test accuracy |
|---|---|---|
| 1 | 1.065 | 57.9 % |
| 2 | 0.909 | 64.1 % |
| 3 | 0.784 | 62.9 % |
| 5 | 0.650 | 73.4 % |
| 10 | 0.506 | 75.1 % |
| 15 | 0.421 | 74.8 % |

Training time: ~34 s on CPU.

### Accuracy vs. SNR (pulse classes only)

| SNR bin | Accuracy |
|---|---|
| −12 … −9 dB | 14.7 % |
| −9 … −6 dB | 29.3 % |
| −6 … −3 dB | 49.7 % |
| −3 … 0 dB | 76.7 % |
| 0 … 3 dB | 92.0 % |
| 3 … 6 dB | 97.5 % |
| 6 … 9 dB | 98.9 % |
| 9 … 12 dB | 98.8 % |

**Interpretation:** above about 3 dB the classifier is above 97 % accurate. The overall 74.8 % is pulled down by the low-SNR region where the pulse is buried in noise.

The confusion matrix shows an interesting bias: when the network is unsure, it often answers **Barker-13** (about 22 % of constant-frequency pulses and 20 % of LFM pulses are labelled Barker). A plausible explanation — noted in the notebook as an untested hypothesis — is that Barker's phase flips spread its spectrum, and a noisy pulse of any type looks spectrally similar.

### PyTorch vs. TensorFlow

| Framework | Parameters | Test accuracy |
|---|---|---|
| PyTorch | 44 196 | 74.8 % |
| TensorFlow / Keras | 44 196 | 72.6 % |

This gap does **not** mean one library is better. It is a single run, and the two frameworks use different defaults (weight initialisation, padding details, BatchNorm momentum), so results shift with the seed.

## PyTorch vs. TensorFlow: what actually differs

| Aspect | PyTorch | TensorFlow (Keras) |
|---|---|---|
| Model definition | Subclass `nn.Module`, write `forward()` | `tf.keras.Sequential([...])` list of layers |
| Training loop | You write it yourself (5 lines per step) | `model.compile(...)` + `model.fit(...)` |
| Data layout for 1-D conv | `(batch, channels, time)` | `(batch, time, channels)` |
| Final layer / loss | `Linear` + `CrossEntropyLoss` (takes logits) | `Dense` + `SparseCategoricalCrossentropy(from_logits=True)` |
| Device handling | Explicit `.to(device)` | Automatic |
| Defaults | Kaiming-uniform init; BatchNorm running stats update weight 0.1 (`momentum=0.1`) | Glorot-uniform init; BatchNorm running stats update weight 0.01 (`momentum=0.99`, opposite convention) |

The underlying ideas — tensors, autograd, layers, optimisers — are the same in both.

## Exercises

Suggested experiments from the end of the notebook:

1. **Remove the `BatchNorm1d` lines.** How much does accuracy drop for the same training time?
2. **Change `stride=2` to `stride=1`.** How do training time and accuracy change?
3. **Remove the `nn.ReLU()` lines.** What is lost without the nonlinearity?
4. **Add a new waveform class** (e.g. a Frank polyphase code). You will need to update `CLASSES`, `make_pulse`, `Linear(64, 4)` and every other place where the number 4 is hard-coded (`rng.integers(0, 4, ...)`, `np.zeros((4, 4))`, the confusion-matrix loops, `layers.Dense(4)`).

Further ideas:

- Train on more data, or add dropout / weight decay, and see whether the overfitting gap closes.
- Train separate models only on high-SNR data and test on low SNR (and vice versa).
- Compare against a classical baseline, e.g. features from the instantaneous frequency or an ambiguity-function statistic.
- Run several seeds for both frameworks and compare the *distribution* of accuracies rather than a single number.

## Limitations

- **The data is synthetic.** There is no channel distortion, multipath, interference, clutter, or receiver impairment (IQ imbalance, phase noise, ADC effects). Do not expect the same accuracy on real recordings.
- Results come from **a single run** per framework; no confidence intervals.
- The model is intentionally small and simple for teaching purposes — it is not tuned for maximum accuracy.

## Project layout

```text
.
├── pytorch_tensorflow_radar.ipynb   # the notebook, with stored outputs
├── README.md                        # this file
└── CLAUDE.md                        # guidance for Claude Code when editing the project
```
