## Tuning Deep Learning Models & RNN/LSTM for Time Series Prediction

## Session Objectives & Roadmap

- **Structured Capacity Tuning (Depth & Width)**
  - Learn structured heuristics for tuning **depth (number of layers)** and **width (number of neurons)** without overfitting.
  - Distinguish **underfitting (high bias)** from **overfitting (high variance)** using learning curves, train/validation gaps, and parameter budgets before changing architectures.
  - Understand why brute-force scaling fails in production (latency spikes, VRAM/GPU OOM errors, longer training cycles, and diminishing returns).
  - Build a disciplined "change one lever at a time" experimentation habit tied to clear validation metrics.

- **Practical CNN Tuning Strategies**
  - Apply **CNN tuning strategies**—kernel choices, regularization, learning rate schedules, and data pipelines—for stronger generalization.
  - Balance feature extraction capacity (`Conv2D` filters, `GlobalAveragePooling2D`) against head bloat (`Flatten + Dense`) and memory overhead.
  - Treat input pipelines (`tf.data` prefetching, caching, label-preserving augmentation, normalization) as first-class model hyperparameters.
  - Move beyond headline accuracy by inspecting confusion matrices, precision/recall trade-offs, and misclassified slices.

- **Sequential Modeling & Time Series Forecasting**
  - Understand **RNN and LSTM(Long Short-Term Memory) architectures** for sequential data and **time series prediction**.
  - Contrast i.i.d. tabular/vision assumptions against temporal ordering, autocorrelation, seasonality, regime shifts, and lag dependencies.
  - Connect vanishing/exploding gradients in vanilla RNNs to the gated cell-state design in LSTMs (and when **GRUs**(**Gated Recurrent Unit**)  or simpler baselines make sense).
  - Enforce leakage-free time-series framing: chronological splits, train-only scaling, sliding lookback windows, and naive persistence benchmarks.

## Deciding the Number of Layers (Network Depth)
- **Shallow vs. deep trade-off:** Shallow networks fit smooth functions but struggle with hierarchical features, while deeper networks build layered abstractions at the cost of vanishing/exploding gradients and higher overfitting risk.
- **Start with a compact baseline:** Begin with 1–2 hidden layers (for MLP(**Multilayer Perceptron**)/tabular) or a minimal conv stack (for vision) and confirm data pipeline and loss health before scaling.
- **Scale depth incrementally:** Add layers only when validation performance plateaus from underfitting, pairing them with `BatchNormalization`/`LayerNormalization`, residual connections, `Dropout`, and `EarlyStopping`.
- **Monitor the train–validation gap:** Rising validation loss alongside falling training loss signals excess capacity or memorized noise—stop deepening and regularize instead.


## Deciding the Number of Neurons (Network Width)
- Representational Bandwidth & Bias-Variance Balance**
  - Width controls how much information each layer can encode in parallel at a single abstraction level.
  - Too few neurons create **information bottlenecks** (high bias / underfitting), while too many neurons inflate parameter counts, VRAM usage, and variance (high variance / overfitting)—especially on small or noisy datasets.
  - Widening a single layer rarely rescues a task that lacks hierarchical depth; conversely, adding wide layers without data scaling often leads to rapid memorization.

- **Hardware & Alignment Heuristics**
  - Align initial layer widths with input dimensionality, feature redundancy, and target complexity rather than arbitrary powers of two.
  - Multiples of **32 or 64** frequently map cleanly to GPU tensor cores, warp/SIMD execution, and memory alignment, improving throughput.
  - Check **FLOPs, activation memory, and inference latency** alongside accuracy—wide dense layers can dominate memory bandwidth even when parameter counts look modest.

- **Tapered, Bottleneck, and Expanding Shapes**
  - Use **tapered or bottleneck widths** (e.g., `256 -> 128 -> 64`) in MLPs, encoders, and classification heads to compress redundant features.
  - In CNNs, pair **spatial downsampling with expanding channel widths** (e.g., `32 -> 64 -> 128 -> 256`) so lost spatial resolution is compensated by richer feature channels.
  - Avoid sudden, massive width jumps into the output head where most parameters can quietly sit idle.

- **Coupling Width with Regularization & Validation**
  - Never widen a network in isolation—pair extra capacity with **Dropout**, **L2 weight decay (kernel regularizer)**, **BatchNormalization/LayerNormalization**, or stronger data augmentation.
  - Use **validation curves and parameter-efficiency checks** (accuracy per million parameters or per ms latency) to decide whether a wider model actually earns its cost.
  - Consider **width vs. dataset size**: when samples are scarce, prune or regularize wide layers first before collecting more labeled data.

## CNN Tuning for Better Performance
- **Architectural & Feature-Extractor Levers**
  - Balance `Conv2D` filter counts across blocks and prefer stacked `3x3` convolutions over large single kernels for comparable receptive fields with fewer parameters.
  - Compare strided convolutions against pooling layers (`MaxPooling2D` / `AveragePooling2D`) for learnable vs. fixed spatial downsampling.
  - Replace bloated `Flatten + Dense` heads with `GlobalAveragePooling2D` (often paired with light `Dropout`) to slash parameter counts and reduce overfitting.
  - Check activation choices (`ReLU`, `GELU`, `SiLU`) and normalization placement (`BatchNormalization` before/after activations) when stabilizing deeper conv stacks.

## RNN & LSTM Fundamentals for Time Series Prediction
- **Why Sequential Modeling Needs Recurrent State**
  - Standard feed-forward / MLP networks treat samples as independent, discarding order, lag structure, and autocorrelation.
  - Time series often combine trend, seasonality, regime shifts, and delayed cause-effect dynamics across multiple steps.
  - Hidden recurrent state summarizes past context into a compact vector, though long-horizon memory remains a core bottleneck.

- **Vanilla RNN Mechanics & Gradient Failures**
  - Updates hidden state recursively: $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$.
  - Backpropagation Through Time (BPTT) repeatedly multiplies Jacobians across steps, causing **vanishing gradients** (forgetting early lags) or **exploding gradients** (unstable weights/NaNs).
  - Practical mitigations in vanilla RNNs include truncated BPTT, gradient clipping (`clipnorm`/`clipvalue`), and shorter lookback windows.


- **LSTM Cell State & Three-Gate Architecture**
  - Introduces an explicit **cell state $c_t$** acting as an additive information highway to preserve long-range signals better than multiplicative recurrence alone.
  - **Forget gate ($f_t$):** $\sigma(W_f [h_{t-1}, x_t] + b_f)$ — decides what fraction of prior $c_{t-1}$ to retain or drop (e.g., resetting across regime breaks).
  - **Input gate ($i_t$) & candidate ($\tilde{c}_t$):** $i_t = \sigma(\dots)$, $\tilde{c}_t = \tanh(\dots)$ — selects which new observations to write into $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$.
  - **Output gate ($o_t$):** $o_t = \sigma(\dots)$ — filters the updated cell state into the next hidden output $h_t = o_t \odot \tanh(c_t)$.


## Time Series Framing, Validation & Lab Preview

- **Sliding Window Construction & Tensor Shapes**
  - Convert 1D or multivariate sequences into supervised lookback windows `X` of shape `(samples, lookback_steps, n_features)` and target `y` aligned to `t + horizon`.
  - Choose `lookback_steps` to cover dominant seasonality/lags without adding excessive noise or shrinking usable training windows.
  - Decide explicitly between **direct** (one model per horizon), **recursive/autoregressive** (error accumulation risk), or **multi-output** forecasting before coding the loss.

- **Strict Leakage Prevention & Scaling Rules**
    - Use **chronological splits only** (train -> validation -> test, or rolling/expanding walk-forward CV); never randomly shuffle time-series windows across boundaries.
    - Fit scalers (`StandardScaler` or `MinMaxScaler`) exclusively on the **training split**, then transform validation/test—and invert scaling before computing business-scale error metrics.
    - Guard against subtle window-boundary leaks (e.g., overlapping target horizons crossing split cuts or future covariates sneaking into features).


### Key Takeaways & Experimentation Checklist
- **Capacity Before Complexity**
  - Lock down data cleanliness, leak-free splits, and a simple baseline before widening or deepening any network.
  - Treat architecture changes, regularization, and learning-rate schedules as coupled levers—not isolated magic switches.

- **Vision Tuning Discipline**
  - Favor compact feature extractors (`3x3` stacks, `GlobalAveragePooling2D`), domain-safe augmentation, and `EarlyStopping(restore_best_weights=True)`.
  - Pair aggregate accuracy with confusion matrices and error slices to catch hidden failures early.

- **Sequence & Time Series Rigor**
  - Respect temporal order with chronological splits, train-only scalers, and clear `(samples, lookback_steps, n_features)` window contracts.
  - Always beat naive persistence on MAE/RMSE across regimes before promoting an RNN/LSTM model.