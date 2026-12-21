# Session 8 — Dropout, Early Stopping & Data Augmentation

---

## 1. Dropout Regularization & Inverted Dropout

* **Core Idea:** During each training step, randomly zero out hidden units in layer $l$ with drop probability $p$ (equivalently keeping units active with probability $q = 1 - p$), preventing neurons from co-adapting to rely on specific neighboring units and acting like an ensemble of thinned sub-networks.
* **Inverted Dropout (Training vs. Inference Consistency):**
  * **Forward Pass (Training):** Sample a binary mask $D^{[l]} \sim \text{Bernoulli}(1 - p)$ matching the shape of $A^{[l]}$, zero out dropped units, and scale surviving activations by $\frac{1}{1 - p}$:
    $$\tilde{A}^{[l]} = \frac{A^{[l]} \odot D^{[l]}}{1 - p}$$
    Because $\mathbb{E}[\tilde{A}^{[l]}] = A^{[l]}$, expected activation magnitudes remain unchanged between training and inference.
  * **Backward Pass (Training):** Apply the **same mask and scaling factor** to the upstream gradient so gradients flow only through units that were active during the forward pass:
    $$d\tilde{A}^{[l]} = \frac{dA^{[l]} \odot D^{[l]}}{1 - p}$$
  * **Inference / Evaluation (`model.eval()`):** Disable dropout completely ($p = 0$, $q = 1.0$) so all units contribute deterministically without needing any weight rescaling.
* **Where Dropout Is Applied:** Typically applied to hidden activations ($A^{[1]}, \dots, A^{[L-1]}$)—never to the final output logits/probabilities, and rarely directly to low-dimensional raw input features.
* **Edge Cases:**
  * **Forgetting the $\frac{1}{1 - p}$ scaling factor:** Omitting the inverted scaling shifts activation magnitudes downward during training relative to test time, degrading inference calibration.
  * **Leaving dropout active during evaluation:** Failing to switch off dropout during validation or testing injects random noise into predictions and makes evaluation metrics non-deterministic.
  * **Using a new mask in backward propagation:** Generating a fresh random mask in backprop instead of caching $D^{[l]}$ from the forward pass sends gradients through units that were zeroed out.

---

## 2. Early Stopping
* **Core Mechanism:** Monitor validation loss (or validation error) at regular intervals across training epochs and halt training once generalization stops improving, before the network memorizes training noise.
* **Best-Checkpoint Restoration:** Save a deep copy of the model weights (`best_params` / `state_dict()`) whenever validation loss reaches a new minimum, and restore those best parameters after stopping rather than keeping the final epoch's weights.
* **Why It Acts as Regularization:** Limiting effective training duration restricts how far weights can grow away from small initial values, constraining effective model capacity similarly to L2 weight decay without adding an explicit penalty term to the loss.
* **Patience & Minimum Delta:** Configure a `patience` window (number of checks without improvement) and an optional `min_delta` threshold so transient validation fluctuations do not trigger premature stopping.
* **Edge Cases:**
  * **Noisy validation curves:** Small validation splits or mini-batch updates cause jagged validation loss; setting `patience = 0` stops on the first tiny upward jitter instead of allowing continued progress.
  * **Stopping on training loss or test loss:** Stopping on training loss never detects overfitting, while stopping on test loss leaks test information into model selection.

---
## 3. Data Augmentation

* **Core Mechanism:** Synthesize realistic, **label-preserving** transformations of existing training examples (such as horizontal flips, small rotations, random crops/translations, or mild Gaussian feature jitter) to expand effective dataset diversity and teach invariance to harmless variations.
* **Strict Split Isolation:** Apply augmentation **exclusively to the training set**—never augment validation or test splits so evaluation metrics reflect clean, unmodified real-world inputs.
* **Domain-Specific Transformations:**
  * **Images / Spatial Grids:** Random horizontal flips, small rotations ($\pm 10^\circ$–$15^\circ$), random crops with padding, and mild brightness/contrast jitter.
  * **Tabular / Continuous Features:** Small Gaussian noise perturbation ($\tilde{x} = x + \epsilon$, $\epsilon \sim \mathcal{N}(0, \sigma^2)$) scaled relative to feature standard deviations.
* **Edge Cases:**
  * **Label-destroying augmentations:** Transformations that alter class semantics corrupt training labels—for example, vertical/horizontal flips on asymmetric digits (`6` vs. `9`, `2` vs. `5`), road-sign turn directions, or sign-sensitive tabular features.
  * **Data leakage before splitting:** Always split into train, validation, and test sets **before** generating augmented samples; augmenting first puts near-duplicate versions of the same record across both train and validation/test sets.

---

## 4. Lab Workflow — Implementing Dropout, Early Stopping & Augmentation

1. **Establish a Clean Split & Overfitting Baseline:** Partition the dataset into disjoint **train**, **validation**, and **test** sets (fitting feature scalers strictly on the training split), and train an unregularized baseline network that visibly overfits.
2. **Implement Inverted Dropout:** Add mask sampling ($D^{[l]}$) and $\frac{1}{1 - p}$ scaling in `forward_propagation`, reuse the cached mask and scaling in `backward_propagation`, and bypass dropout during validation and test evaluation.
3. **Implement Early Stopping with Checkpointing:** Track validation loss every epoch, snapshot the weights achieving the lowest validation loss, stop after `patience` non-improving checks, and restore the best snapshot.
4. **Add Label-Safe Training Augmentation:** Apply domain-appropriate, label-preserving transformations inside the training data pipeline while keeping validation and test inputs untouched.
5. **Run Controlled Ablations & Compare:** Evaluate **Baseline**, **+ Dropout**, **+ Early Stopping**, **+ Data Augmentation**, and **Combined** runs using identical seeds and report train, validation, and final held-out test metrics.
6. **Edge Cases:**
   * **Augmentation leakage or test-based checkpointing:** Never evaluate early stopping on test loss, and never leak augmented copies of validation/test records into training.
   * **Over-regularizing small networks:** Stacking high dropout rates ($p \ge 0.5$), aggressive noise augmentation, and short early-stopping patience simultaneously on a small network can cause severe underfitting.