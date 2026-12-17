# Shallow Neural Networks

## Single-Neuron & Shallow Network Structure
- Binary logistic regression can be viewed as a **single-neuron neural network** with a sigmoid output:
  - Linear score: $z = w^T x + b$
  - Prediction: $\hat{y} = a = \sigma(z) = P(y=1 \mid x)$
  - Decision boundary: linear in feature space ($w^T x + b = 0$), even though $\hat{y}$ is non-linear in $z$.
- **Activation functions in shallow networks:**
  - *Output layer (binary classification):* Sigmoid maps logits to $(0, 1)$ probabilities.
  - *Hidden layers:* Sigmoid, Tanh, or ReLU introduce non-linearity across hidden units.
  - *Trade-offs:* Tanh is zero-centered; ReLU avoids positive saturation; Sigmoid saturates at extreme $|z|$ values.
  - *Edge case — Dead or saturated units:* Large initial weights can push activations into flat zones with near-zero gradients.

  ## Vectorization, Cost Function & Gradient Descent
- **Vectorized batch computation:**
  - $Z = XW + b$ or $Z = WX + b$ across $m$ training examples eliminates slow Python loops and leverages BLAS/GPU matrix math.
  - *Edge case — Shape mismatches:* Mixing row-wise `(m, n)` vs. column-wise `(n, m)` conventions silently breaks broadcasting.
- **Cost function:**
  - Binary Cross-Entropy (Log Loss) averaged over $m$ samples:
    $$\mathcal{L}(\hat{y}, y) = -\left[y \log(\hat{y}) + (1 - y)\log(1 - \hat{y})\right]$$
  - Convex with a logistic model, unlike MSE with sigmoid which creates flat plateaus and slow gradient descent.
  - *Edge case — $\log(0)$ instability:* Clipping $\hat{y} \in [\epsilon, 1-\epsilon]$ (e.g., $\epsilon = 10^{-15}$) prevents `-inf` or `NaN`.
- **Gradient descent:**
  - Objective: minimize $J(w, b) = \frac{1}{m}\sum_{i=1}^m \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$.
  - Vectorized gradients:
    - $dz = A - Y$ (where $A = \hat{y}$)
    - $dw = \frac{1}{m}X^T dz$ (or $\frac{1}{m}dz X^T$)
    - $db = \frac{1}{m}\sum dz$
  - Update step: $w \leftarrow w - \alpha \, dw$, $b \leftarrow b - \alpha \, db$.
  - *Edge case — Unscaled features & bad learning rate:* Unnormalized features slow or oscillate paths; high $\alpha$ diverges (`NaN`), tiny $\alpha$ stalls.

  ## Backpropagation in Shallow Networks
- **Forward pass:** Computes linear combinations and activations layer by layer while storing intermediate caches.
- **Backward pass:** Applies the chain rule from cost $J$ backward through activations and linear layers to compute parameter gradients.
- **Hidden-layer connection:** Hidden-layer gradients depend on downstream weights and activation derivatives, linking shallow networks directly to multi-layer networks.
- *Edge case — Gradient bugs:* Wrong transpose, missing division by $m$, or forgetting to pass the error signal through hidden activation derivatives.