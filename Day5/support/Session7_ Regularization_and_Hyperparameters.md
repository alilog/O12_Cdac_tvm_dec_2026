# Session 7 — Parameters vs. Hyperparameters & Regularization

### Agenda 
 - Controlling model complexity and generalization in shallow and deep neural networks through parameter vs. hyperparameter discipline, L1/L2 penalties, Frobenius norm weight decay, and structured optimization workflows.

---

---
#### 1. Parameters vs. Hyperparameters
* **Parameters ($W^{[l]}, b^{[l]}$):** Internal model weights and biases learned automatically from training data via forward and backward propagation during gradient descent to minimize the objective function.
* **Hyperparameters ($\alpha$, $\lambda$, hidden units $n^{[l]}$, layer count $L$, activation functions, epochs, batch size, optimizer choice):** Configuration settings chosen before training begins that govern learning dynamics, optimization trajectory, and model capacity.
* **Data Split Hygiene (Train / Validation / Test):**
  * **Training set:** Used exclusively to compute gradients and update parameters ($W^{[l]}, b^{[l]}$).
  * **Validation (dev) set:** Used to compare hyperparameter configurations ($\alpha$, $\lambda$, architecture width/depth) and guide early stopping.
  * **Test set:** Held out until final model selection to obtain an unbiased estimate of real-world generalization.

* **Edge Cases:**
  * **Tuning on test data:** Repeatedly adjusting hyperparameters using test accuracy leaks test signal into model selection and produces overly optimistic performance estimates.
  * **Confusing learned statistics with hyperparameters:** Running statistics (such as training-set feature means $\mu$ and standard deviations $\sigma$ for input standardization) are fitted strictly on the training split and reused unchanged on validation and test sets.


---
| Symbol | Plain-English Meaning | Analogy |
| :--- | :--- | :--- |
| $W^{[l]}$ | Weight matrix of layer $l$ (parameter learned by training) | Importance dials for each input feature |
| $b^{[l]}$ | Bias vector of layer $l$ (parameter learned by training) | Baseline offset / starting shift |
| $\alpha$ | Learning rate (hyperparameter) | Step size when walking downhill |
| $\lambda$ | Regularization strength (hyperparameter) | Size of the "big weights" penalty |
| $n^{[l]}$ | Number of neurons in layer $l$ (hyperparameter) | Width of a team |
| $L$ | Total number of layers (hyperparameter) | Number of departments |
| $m$ | Number of training examples in the batch | Sample count used to average the loss |
| $J_{\text{data}}$ | Raw data error (e.g., cross-entropy) | Score on actual prediction mistakes |
---
---

### Note
- Regularization is a set of rules or penalties you add during training to keep the model simple so it generalizes better to new data 
- Regularization is any technique that restricts a model's freedom during learning—by shrinking parameters, dropping features, or capping capacity—so it stops fitting random noise and captures the underlying signal.

## 2. Why Regularization? (Overfitting & Generalization)

* **The Generalization Problem:** High-capacity neural networks have enough degrees of freedom to memorize noise and outliers in finite training data, resulting in near-zero training loss but high validation/test error (**high variance / overfitting**).
* **How Regularization Helps:** Adding an explicit penalty on parameter magnitude discourages overly complex, jagged decision boundaries and encourages smoother functions that generalize across unseen inputs.
* **Complementary Controls:** Regularization works alongside clean train/val/test splitting, proper input feature scaling (`StandardScaler`), appropriate network width/depth, and early stopping.
* **Edge Cases:**
  * **Underfitting under heavy penalties:** Setting the regularization strength $\lambda$ too large shrinks weights excessively toward zero, flattening the decision boundary and hurting both training and validation accuracy (**high bias**).
  * **Evaluating on tiny datasets without validation checks:** Without a separate validation split, it is impossible to distinguish genuine generalization improvement from memorization.

  ---

## 3. L1 and L2 Regularization

To penalize large weights, we augment the unregularized data loss $J_{\text{data}}(W, b)$ (such as Binary Cross-Entropy) with a regularization term controlled by hyperparameter $\lambda \ge 0$:

* **L2 Regularization (Ridge / Weight Decay):**
  * **Regularized Cost:**
    $$J_{\text{L2}} = J_{\text{data}}(W, b) + \frac{\lambda}{2m} \sum_{l=1}^{L} \|W^{[l]}\|_F^2$$
  * **Gradient & Weight Update:** Differentiating with respect to $W^{[l]}$ adds $\frac{\lambda}{m} W^{[l]}$ to $dW^{[l]}$, producing a multiplicative decay factor before the data gradient step:
    $$dW^{[l]} = dW_{\text{data}}^{[l]} + \frac{\lambda}{m} W^{[l]} \implies W^{[l]} \leftarrow \left(1 - \frac{\alpha \lambda}{m}\right) W^{[l]} - \alpha\, dW_{\text{data}}^{[l]}$$
  * **Effect:** Smoothly shrinks all weights proportionally toward zero without forcing exact zeros, distributing influence evenly across correlated features.

* **L1 Regularization (Lasso):**
  * **Regularized Cost:**
    $$J_{\text{L1}} = J_{\text{data}}(W, b) + \frac{\lambda}{m} \sum_{l=1}^{L} \|W^{[l]}\|_1 = J_{\text{data}}(W, b) + \frac{\lambda}{m} \sum_{l=1}^{L} \sum_{i,j} |w_{ij}^{[l]}|$$
  * **Gradient & Weight Update:** Adds a constant-magnitude step $\frac{\lambda}{m} \operatorname{sign}(W^{[l]})$ to $dW^{[l]}$:
    $$dW^{[l]} = dW_{\text{data}}^{[l]} + \frac{\lambda}{m} \operatorname{sign}(W^{[l]})$$
  * **Effect:** Pushes weak or noisy weights all the way to **exact zero**, creating sparse weight matrices and implicit feature selection.

* **Elastic Net (Combined L1 + L2):** Combines both penalties ($\lambda_1 \|W\|_1 + \frac{\lambda_2}{2} \|W\|_F^2$) to achieve sparsity alongside stable shrinkage when features are correlated.
* **Why Biases ($b^{[l]}$) Are Left Unregularized:** Bias terms control baseline offsets/intercepts rather than feature interaction slopes; regularizing biases rarely reduces variance and can introduce unnecessary underfitting.
* **Edge Cases:**
  * **Non-differentiability at zero in L1:** $|w|$ has a sharp corner at $w = 0$ where $\operatorname{sign}(0)$ is undefined analytically; numerical implementations use a subgradient convention (`np.sign(W)` returns `0.0` at `0.0`).
  * **Framework conventions (`1/m` vs. unscaled $\lambda$):** Classical NumPy formulations scale penalties by $\frac{1}{m}$ (or $\frac{1}{2m}$), whereas frameworks like PyTorch (`weight_decay`) apply $\lambda$ directly to the per-step gradient without dividing by batch size $m$.

---

## 4. The Frobenius Norm

* **Definition:** For any matrix $A \in \mathbb{R}^{n^{[l]} \times n^{[l-1]}}$, the Frobenius norm generalizes the Euclidean ($L_2$) vector norm to matrices as the square root of the sum of squared entries:
  $$\|A\|_F = \sqrt{\sum_{i=1}^{n^{[l]}} \sum_{j=1}^{n^{[l-1]}} a_{ij}^2} = \sqrt{\operatorname{tr}(A^\top A)}$$
* **Why Squared Frobenius Norm ($\|W^{[l]}\|_F^2$) Is Used in L2:**
  * Taking the square removes the square root, making $\|W^{[l]}\|_F^2 = \sum_{i,j} (w_{ij}^{[l]})^2$ smooth and differentiable everywhere with respect to every weight entry $w_{ij}^{[l]}$.
  * Including the $\frac{1}{2}$ factor in $\frac{\lambda}{2m} \|W^{[l]}\|_F^2$ cancels the exponent $2$ during differentiation, yielding the clean linear gradient $\frac{\lambda}{m} W^{[l]}$.
* **Edge Cases:**
  * **Confusing $\|W\|_F$ with $\|W\|_F^2$ or missing $\frac{1}{2}$:** Forgetting to square the norm or omitting the $\frac{1}{2}$ factor changes the effective penalty gradient by a factor of $2$ (or introduces division by $\|W\|_F$).
  * **Summing across all layers:** Ensure the regularization sum iterates over every weight matrix $W^{[1]}, \dots, W^{[L]}$ rather than only the output layer.


---

## 5. Lab Workflow — Implementing L1 & L2 Regularization

1. **Establish an Overfitting Baseline:** Start with a multi-unit shallow or deep neural network on a noisy, non-linear binary classification dataset where unregularized training visibly overfits (high train accuracy, noticeably lower validation/test accuracy).
2. **Update Cost Computation (`compute_cost`):** Compute unregularized cross-entropy data loss $J_{\text{data}}$ separately, then add the L1 ($\frac{\lambda_1}{m} \sum_l \|W^{[l]}\|_1$) and/or L2 ($\frac{\lambda_2}{2m} \sum_l \|W^{[l]}\|_F^2$) penalty terms to obtain total cost $J_{\text{total}}$.
3. **Update Backward Propagation (`backward_propagation`):** Add the penalty derivative terms ($\frac{\lambda_1}{m} \operatorname{sign}(W^{[l]})$ and/or $\frac{\lambda_2}{m} W^{[l]}$) directly to each layer's weight gradient $dW^{[l]}$, leaving $db^{[l]}$ unchanged.
4. **Verify Gradients:** Run finite-difference gradient checks (or compare against PyTorch autograd) on small synthetic matrices before running full training loops.
5. **Edge Cases:**
   * **Cost vs. data loss comparison:** Always log both $J_{\text{data}}$ (unregularized cross-entropy) and $J_{\text{total}}$; comparing $J_{\text{total}}$ across different $\lambda$ values is misleading because larger $\lambda$ inflates the penalty term even when classification error improves.

---

## 6. Lab Workflow — Improving Learning Algorithm Performance

1. **Controlled Ablation Experiments:** Compare four configurations under identical random seeds and data splits:
   * Unregularized baseline ($\lambda_1 = 0, \lambda_2 = 0$)
   * L2-regularized ($\lambda_2 > 0$)
   * L1-regularized ($\lambda_1 > 0$)
   * Combined L1 + L2 (Elastic Net)
2. **Hyperparameter Sweep:** Systematically vary learning rate $\alpha$ and regularization strength $\lambda$ on a logarithmic grid (e.g., $\lambda \in \{0.001, 0.01, 0.1, 1.0\}$) using the validation set.
3. **Diagnostic Visualization:**
   * Plot **train vs. validation loss and accuracy curves** across epochs to spot divergence (overfitting) or flat stagnation (underfitting).
   * Plot **2D decision boundaries** and **weight histograms / sparsity counts** (`np.isclose(W, 0)`) to observe boundary smoothing under L2 and exact zeroing under L1.
4. **Final Evaluation:** Lock the winning hyperparameters and evaluate once on the held-out test set.
5. **Edge Cases:**
   * **Unscaled features:** Regularization penalizes all weights equally; if input features span wildly different numeric ranges, weights attached to small-scale features are penalized disproportionately unless features are standardized first.
   * **Learning rate + large $\lambda$ instability:** When $\frac{\alpha \lambda}{m} > 1$, the weight-decay multiplier $(1 - \frac{\alpha \lambda}{m})$ turns negative, causing weights to oscillate and diverge.
