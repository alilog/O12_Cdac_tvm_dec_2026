# RMSProp, Momentum & Gradient Descent Lab

## 1. Ways to Step Down the Loss Hill (Gradient Descent Variants)

- **Everyday Analogy:** Think of finding the lowest spot in a hilly valley while blindfolded. How often you check the slope—and how much you remember from previous steps—changes how fast and smoothly you get there.
- **Core Goal:** Lower loss steadily without blowing up or getting stuck, while still generalizing well to unseen data.
- **Batch GD:** Checks the whole dataset before taking a single step—smooth path, but slow and memory-heavy on bigger datasets.
- **Mini-Batch GD:** Checks a small shuffled group of examples per step—a practical middle ground that keeps updates frequent and uses hardware efficiently.
- **AdaGrad:(Adaptive Gradient Algorithm)** Keeps a running total of *all* past squared gradients for each weight—helpful early on, but steps can shrink smaller and smaller over time.
- **Step Decay Risk:** Dropping the learning rate too sharply or using unscaled steps can slow learning to a crawl before the model finishes improving.

**Note : AdaGrad (Adaptive Gradient Algorithm)** is a training optimizer that automatically gives each weight its own learning rate instead of forcing every weight to share one fixed number

---


## 2. Momentum vs. RMSProp (Steady Roll vs. Per-Weight Speedometer)

- **Everyday Analogy:** **Momentum** is like rolling a heavy ball down a slope so it keeps moving smoothly through small bumps. **RMSProp** is like giving each weight its own automatic brake/gas pedal based on how bumpy its recent slopes have been.
- **Momentum:** Tracks gradient velocity (a smoothed running average of recent gradients) to smooth out side-to-side zig-zags and build steady speed.
- **RMSProp:** Tracks recent squared gradients so parameters with big, jumpy gradients get smaller steps while calmer ones keep moving smoothly.
- **Decay Factor:** Controls how quickly old squared gradients fade away so step sizes don't dry up completely over longer training runs.

---

## 3. What to Expect in Practice

- **Momentum SGD:**
  - Smooths out back-and-forth bouncing across steep narrow valleys
  - Pairs nicely with learning rate schedules
  - Sensitive to the starting learning rate—too large can overshoot, too small moves slowly
- **RMSProp:**
  - Adjusts step scale per parameter instead of using one fixed scale everywhere
  - Copes well when different features or layers have uneven gradient sizes
  - Needs tuning for `epsilon` (prevents division by zero) and `rho` (the decay factor)

---


## 4. Quick Lab Steps (Fashion MNIST & Digits MNIST)

1. **Prep the Data:** Scale Fashion MNIST and Digits MNIST inputs cleanly before training.
2. **Write the Optimizers:** Code GD, Momentum, and RMSProp so you see how each update rule works.
3. **Train in Keras:** Run matching models on both datasets in TensorFlow/Keras.
4. **Compare Results:** Look side-by-side at training speed, loss curves, and accuracy across runs.