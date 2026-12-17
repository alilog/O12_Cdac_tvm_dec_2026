# Slide 1: Sessions 2 & 3 — Shallow Neural Networks & Logistic Regression
- Next-Gen AI: Deep Neural Networks (4T + 4L + 2SL)
- Bridging classical ML intuition with vectorized neural network training
- Covers forward/backward pass, cost functions, activations, gradient descent, and end-to-end lab workflow

# Slide 2: Introduction to Deep Learning & Neural Networks
- Deep learning learns multi-stage representations from raw or low-level features
- Vectorized batch computation: $Z = XW + b$ or $Z = W X + b$ across $m$ training examples
- Why vectorization matters: eliminates slow Python loops and leverages BLAS/GPU matrix math
- Edge case — Shape mismatches: mixing row-wise `(m, n)` vs. column-wise `(n, m)` conventions silently breaks broadcasting

# Slide 3: Practical Applications of Neural Networks
- High-impact domains: image/video recognition, speech & audio, NLP/text classification, anomaly & fraud detection
- When neural nets outperform classical ML: large datasets, complex non-linear interactions, unstructured inputs
- When simpler models win: small datasets, high interpretability requirements, tabular data with strong domain features
- Edge case — Data leakage & distribution shift: train/test leakage or real-world shift inflates validation accuracy

# Slide 4: "Hello World" of Neural Networks — Logistic Regression
- Viewing binary logistic regression as a single-neuron neural network with sigmoid output
- Linear score $z = w^T x + b$ followed by probability prediction $\hat{y} = a = \sigma(z) = P(y=1 \mid x)$
- Decision boundary: linear in feature space ($w^T x + b = 0$), even though $\hat{y}$ is a non-linear function of $z$
- Edge case — Class imbalance & threshold choice: accuracy misleads on skewed classes; default $0.5$ threshold may not fit cost trade-offs

# Slide 5: Cost Function for Logistic Regression
- Binary Cross-Entropy (Log Loss): $\mathcal{L}(\hat{y}, y) = -\left[y \log(\hat{y}) + (1 - y)\log(1 - \hat{y})\right]$, averaged over $m$ samples
- Why not MSE with sigmoid? Non-convex loss surface creates flat plateaus and slow gradient descent
- Convexity of log-loss with logistic model: guarantees a single global minimum for clean optimization
- Edge case — $\log(0)$ numerical instability: clipping $\hat{y} \in [\epsilon, 1-\epsilon]$ (e.g., $\epsilon = 10^{-15}$) prevents `-inf` or `NaN` in loss

# Slide 6: Activation Functions in Shallow Networks
- Output layer for binary classification: Sigmoid maps logits to $(0, 1)$ probabilities
- Hidden layers in shallow networks: Sigmoid, Tanh, or ReLU introduce non-linearity across hidden units
- Choice trade-offs: Tanh is zero-centered; ReLU avoids positive saturation; Sigmoid saturates at extreme $|z|$
- Edge case — Dead or saturated units: large initial weights push activations into flat zones with near-zero gradients

# Slide 7: Gradient Descent for Logistic Regression
- Objective: minimize cost $J(w, b) = \frac{1}{m}\sum_{i=1}^m \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$
- Clean vectorized gradients for logistic regression with sigmoid + BCE:
  - $dz = A - Y$ (where $A = \hat{y}$), $dw = \frac{1}{m} X^T dz$ (or $\frac{1}{m} dz X^T$), $db = \frac{1}{m}\sum dz$
- Update step: $w \leftarrow w - \alpha \, dw$, $b \leftarrow b - \alpha \, db$ with learning rate $\alpha$
- Edge case — Unscaled features & bad learning rate: unnormalized features cause slow/oscillating paths; high $\alpha$ diverges (`NaN`), tiny $\alpha$ stalls

# Slide 8: Overview of Backpropagation in Shallow Networks
- Forward pass computes linear combinations and activations layer by layer, storing intermediate caches
- Backward pass applies the chain rule from cost $J$ backward through activations and linear layers to get parameter gradients
- Connects directly to multi-layer/shallow nets: hidden-layer gradients depend on downstream weights and activation derivatives
- Edge case — Gradient bugs: wrong transpose, missing division by $m$, or forgetting to pass error signal through hidden activation derivative

# Slide 9: Lab Workflow — Dataset Understanding & Setup
- Environment check: verify Jupyter Notebook, NumPy, Pandas, Matplotlib/Seaborn, and Scikit-Learn are installed
- Dataset exploration: inspect shapes, class balance, missing values, feature ranges, and train/test split
- Preprocessing hygiene: fit scalers/imputers only on training data to prevent data leakage
- Edge case — Unsplit or unscaled inputs: evaluating on training data or skipping scaling distorts optimization and metrics

# Slide 10: Lab Workflow — Forward/Backward Pass, Training & Evaluation
- Step 1 — Implement activation & cost functions with numerical guards (`clip`, stable sigmoid)
- Step 2 — Implement forward pass, loss computation, backward pass, and gradient descent loop
- Step 3 — Build, test, and optimize model: tune learning rate $\alpha$ and iterations while monitoring loss curve
- Step 1 — Make predictions: convert probabilities to class labels and evaluate on test set (avoiding overfitting)
- Edge case — Loss rising or flatlining: check learning rate $\alpha$, feature scaling, gradient signs, and train vs. test performance gap