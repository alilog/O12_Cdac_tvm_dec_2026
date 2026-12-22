# Session 10 — Batch Normalization & Data Normalization Methods

**Instructor:** Ali | **Track:** Next-Gen AI: Deep Neural Networks

Stabilizing activations, internal feature scales, and deep optimization dynamics across input preprocessing, Batch Normalization, and alternative normalization schemes.

---

## 1. Input & Feature Normalization vs. Activation Normalization

- **Input / Feature Normalization:** Scales raw input features before feeding the network (such as standardization to zero mean and unit variance, or min-max scaling) so feature dimensions share comparable magnitudes.
- **Activation Normalization:** Normalizes hidden pre-activations or activations *inside* the network across training steps to curb internal covariate shift and stabilize layer inputs.
- **Why Input Scaling Alone Is Not Enough:** Scaling inputs at the entry layer does not stop intermediate activation distributions from shifting as earlier layer weights update during training.
- **Edge Cases:**
  - **Fitting scalers on validation/test sets:** Always fit input scalers strictly on the training split and apply the learned parameters to validation and test splits.

---

## 2. Batch Normalization — Training & Inference Mechanics

- **Training Pass Over Mini-Batch:** Given a mini-batch $B = \{x_1, \dots, x_m\}$, compute batch mean $\mu_B$ and variance $\sigma_B^2$, normalize each activation, and apply learnable scale $\gamma$ and shift $\beta$:
  $$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$
- **Running Population Statistics for Inference:** Track running estimates $\mu_{\text{pop}}$ and $\sigma_{\text{pop}}^2$ via exponential moving averages (momentum) during training so inference can use fixed population statistics deterministically when mini-batches are small or absent.
- **Optimization & Regularization Benefits:** Mini-batch statistics add a mild regularizing effect and allow higher learning rates with reduced sensitivity to weight initialization.
- **Edge Cases:**
  - **Mini-batch size of $1$ or tiny batches:** Batch variance $\sigma_B^2$ becomes noisy or zero-variance when $m = 1$, requiring careful handling of $\epsilon$ and running statistics.

---

## 3. Alternative Normalization Methods (LayerNorm, GroupNorm, InstanceNorm)

- **Layer Normalization (LayerNorm):** Normalizes across all features *within each individual sample*, independent of batch size—widely used in Transformers and sequence models.
- **Group Normalization (GroupNorm):** Divides channels into groups and normalizes within each group per sample, working well on vision tasks with small batch sizes.
- **Instance Normalization (InstanceNorm):** Normalizes per channel per single sample, commonly applied in style transfer and generative image models.
- **Edge Cases:**
  - **Choosing normalization by batch regime:** BatchNorm depends on statistics across samples in a batch, whereas LayerNorm and GroupNorm stay consistent even at `batch_size = 1`.

---

## 4. Lab Workflow — Programming Exercise for Normalization

1. **Implement Normalization Layers:** Code **Batch Normalization** (forward pass with mini-batch mean/variance, running mean/variance updates, $\gamma, \beta$ affine transform, and inference mode using running stats) alongside **Input Standardization** and **Layer Normalization**.
2. **Compare Training Regimes:** Compare training stability, convergence speed, and validation/test loss across unnormalized, input-standardized, BatchNorm, and LayerNorm models.
3. **Inspect Activations & Batch Sizes:** Check activation means and variances before and after normalization, and test small-batch vs. full-batch behavior.
4. **Edge Cases:**
   - **Forgetting `training=False` at evaluation time:** Using mini-batch statistics instead of running population statistics during evaluation produces inconsistent predictions.