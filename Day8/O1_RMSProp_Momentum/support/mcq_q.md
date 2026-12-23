# RMSProp, Momentum & Gradient Descent Lab — Multiple Choice Questions (MCQs)

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Batch/Mini-Batch GD, AdaGrad, Momentum, RMSProp & TensorFlow Lab Benchmarks

---

## Questions

### Q1. Batch GD vs. Mini-Batch GD
How does **mini-batch gradient descent** differ from **batch gradient descent** when lowering loss on a dataset?

- **A)** Mini-batch GD updates parameters over shuffled subsets per step, whereas batch GD computes a full-dataset step per update
- **B)** Mini-batch GD never updates weights until every epoch finishes
- **C)** Batch GD scales each parameter using recent squared gradients (`rho`), while mini-batch GD uses zero learning rate
- **D)** There is no difference between batch GD and mini-batch GD

### Q2. AdaGrad & Step Decay Risk
What characterizes **AdaGrad**, and what is a risk associated with step decay / unscaled steps during optimization?

- **A)** AdaGrad accumulates all squared gradients, and unscaled steps or aggressive decay can cause learning to slow or stall
- **B)** AdaGrad only updates biases and ignores weight matrices
- **C)** Step decay automatically doubles the learning rate after every epoch
- **D)** AdaGrad eliminates the need to scale input features on Fashion MNIST or Digits MNIST

### Q3. Momentum Mechanics
How does **momentum** behave during gradient-based optimization?

- **A)** It smooths updates using gradient velocity and helps damp oscillation across steep ravines
- **B)** It computes exact second-order Hessian inverses at every step
- **C)** It turns off weight updates whenever training loss decreases
- **D)** It replaces the loss function with validation accuracy

### Q4. RMSProp & Decay Factor
How does **RMSProp** adapt parameter updates, and what role does the **decay factor** play?

- **A)** RMSProp scales steps using recent squared gradients, and the decay factor helps prevent vanishing step sizes over time
- **B)** RMSProp sets every parameter's learning rate to `1.0` permanently
- **C)** The decay factor randomly shuffles the test labels each epoch
- **D)** RMSProp only works when batch size equals `1`

### Q5. Momentum SGD vs. RMSProp in Practice
When comparing **Momentum SGD** and **RMSProp** in practice, which statement accurately reflects their trade-offs?

- **A)** Momentum SGD damps oscillation across steep ravines and is sensitive to learning rate scale, while RMSProp adapts per parameter scale and requires tuning `epsilon` and `rho`
- **B)** Momentum SGD never needs learning rate tuning, whereas RMSProp ignores `epsilon` and `rho`
- **C)** RMSProp cannot handle uneven gradient magnitudes across parameters
- **D)** Momentum SGD only applies to unsupervised clustering

### Q6. TensorFlow Lab Workflow on Fashion & Digits MNIST
In the **RMSProp, Momentum & Gradient Descent Lab** on Fashion MNIST and Digits MNIST, what is the intended sequence of steps?

- **A)** Prep/scale datasets, implement GD, Momentum, and RMSProp, train matching Keras models on both datasets, and compare speed, loss, and accuracy curves
- **B)** Train on test data first, skip scaling, and only record final test accuracy without loss curves
- **C)** Use a different model architecture for every optimizer on only one dataset
- **D)** Implement only RMSProp without comparing against GD or Momentum

### Q7. Why Compare Curves Across Both Datasets?
Why is it helpful in the lab to run matching models across **both** Fashion MNIST and Digits MNIST while comparing loss, speed, and accuracy curves?

- **A)** Comparing curves across optimizers and datasets reveals how velocity and per-parameter squared-gradient scaling affect convergence speed and stability under different data patterns
- **B)** Because Fashion MNIST and Digits MNIST have identical gradient magnitudes on every step
- **C)** Because running two datasets automatically sets `epsilon` to zero
- **D)** Because Keras only supports `RMSProp` on Digits MNIST

### Q8. Tuning RMSProp Hyperparameters
Why must practitioners pay attention to `epsilon` and `rho` when working with **RMSProp**?

- **A)** Because `rho` governs how recent squared gradients are decayed and `epsilon` stabilizes division when scaling step sizes
- **B)** Because `epsilon` controls the number of classes in Fashion MNIST
- **C)** Because `rho` sets the number of layers in the Keras model
- **D)** Neither `epsilon` nor `rho` affects RMSProp updates

---
