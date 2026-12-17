# Shallow Neural Networks

## 1. What is a Shallow Neural Network?
*    - A shallow neural network is a neural network with only one (or very few) hidden layers between the input and the output.

<img src="image.png" alt="Project Logo" width="400" height = "150">

### The Building Block: A Single Neuron

#### Think of a single artificial neuron (or node) as a tiny decision-maker that weighs evidence:
- **Inputs ($x$)**: The clues or features you give it (for example, house size, number of bedrooms, and distance to a train station).
- **Weights ($w$)**: How important each clue is. A bigger weight means "pay closer attention to this clue."
- **Bias ($b$)**: A baseline shift—how easy or hard it is for the neuron to say "yes" even when clues are small.
- **Activation function**: A filter that shapes the final signal. For instance, a sigmoid squashes numbers into a smooth probability between 0 and 1 (like 0.85 = 85% chance).

Even **logistic regression**—a classic machine learning model—is really just one single neuron with a sigmoid filter at the end.

**Why Add a "Hidden Layer"?**
* Adding a **hidden layer** gives the network a team of middle neurons:
    * 1. Each neuron in the hidden layer looks at the inputs in a slightly different way.
    * 2. An activation function (like ReLU or Tanh) adds a "bend" or curve so the network isn't stuck drawing straight lines.
    * 3. The output layer combines those bends to make the final prediction.

## Shallow vs. Deep: Quick Comparison

| Feature | Shallow Neural Network | Deep Neural Network |
| :--- | :--- | :--- |
| **Hidden layers** | Typically **1** (sometimes 2) | **Many** (often dozens or hundreds) |
| **Best suited for** | Tabular data, moderate complexity, fast training | Images, audio, video, complex language tasks |
| **Ease of understanding** | Easier to inspect, debug, and train quickly | More expressive, but harder to tune and interpret |



