### What is Deep Learning?
* - Deep Learning is a subset of machine learning that involves neural networks with many layers (hence "deep"). 
* - It is particularly effective for tasks such as image and speech recognition, natural language processing, and autonomous systems. 
* - Deep learning models automatically learn features from raw data, reducing the need for manual feature extraction.
* - Deep Learning is a subset of Machine Learning that focuses on neural networks with many layers (deep neural networks) to model complex patterns in data. 


### Parts of Deep Learning
* 1. ANN : Artificial Neural Network
* 2. CNN : Convolutional Neural Network
* 3. RNN : Recurrent Neural Network
* 4. LSTM : Long Short-Term Memory
* 5. GAN : Generative Adversarial Network
* 6. Transformer

#### 1. What is ANN? 
 - A computational model emulates the way biological neural networks in the human brain operate. 
 - ANNs consist of layers of 
    * Interconnected nodes (neurons) that can process and transform information. 
    * Weighted connections that determine the strength of the signal between neurons.
    * Activation functions that introduce non-linearity and enable the network to learn complex patterns.
    * Layers that organize neurons into input, hidden, and output layers, allowing the network to learn hierarchical representations of data.
    - Summary on Ann:
        - Designed to recognize patterns.
        - Learns from Data.
        - Make predictions or decisions.
        - without explicit programming of rules.

### History:
- 1943: Warren McCulloch and Walter Pitts : artificial neurons
- 1958: Frank Rosenblatt : Perceptron : Ability to learn simple patterns
- 1969: Marvin Minsky and Seymour Papert : Limitations of Perceptron
- 1980s: Backpropagation algorithm popularized :  training of multi-layer neural networks
- Late 2000s: Deep learning resurgence : Availability of large datasets and powerful GPUs.
- 2012: AlexNet wins ImageNet competition : Breakthrough in deep learning for computer vision.
Summary DL:
- Deep learning is a subset of machine learning that uses neural networks with many layers.

### ANN with modern computing
- Modern computing power, 
- large datasets, and 
- advanced algorithms have enabled the practical use of artificial neural networks (ANNs) in various applications.

### Breakthrough
 - CNN (Convolutional Neural Networks) : Breakthrough in deep learning for computer vision.
 - RNN (Recurrent Neural Networks) : Effective for sequential data such as time series and natural language processing.
 - LSTM (Long Short-Term Memory) : A type of RNN effective for learning long-term dependencies in sequential data. it addresses the vanishing gradient problem commonly encountered in traditional RNNs.
 - Transformer : A type of neural network architecture that has achieved state-of-the-art performance in natural language processing tasks. It relies on **self-attention mechanisms** to process sequential data in parallel.

 ### Real-World Applications of ANN
- **Image Recognition:** ANNs, particularly CNNs, are widely used for tasks such as object detection, facial recognition, and medical image analysis.
- **Speech Recognition**: ANNs, especially RNNs and LSTMs, are used for converting spoken language into text and for voice-controlled applications.
- **Natural Language Processing**: ANNs, particularly Transformers, are used for tasks such as language translation, sentiment analysis, and chatbots.
- **Autonomous Vehicles**: ANNs are used in self-driving cars for tasks such as object detection, lane detection, and decision-making.
- **Financial Forecasting**: ANNs are applied in predicting stock prices, market trends, and risk assessment.
- **Healthcare**: ANNs are used for disease diagnosis, drug discovery, and personalized treatment recommendations.
- **Robotics**: ANNs are employed in robotics for tasks such as motion planning, object manipulation, and human-robot interaction.
---

### Perceptron and neurons:

#### Perceptron:
* - Foundational building block of neural networks and Deep Learning models.
* - It acts as a linear Classifier, determining if an input belongs to one class or another.
* - Performs binary classification by computing a weighted sum of inputs and applying an activation function.
* - The perceptron updates its weights during training using a learning rule based on the error between predicted and actual output.
* - Introduced by Frank Rosenblatt in 1958.


#### Logic Gates Interpretation:
* - Perceptrons can be used to simulate basic logic gates such as AND, OR, and NOT.
* - By setting appropriate weights and biases, a perceptron can mimic the behavior of these gates.
* - This interpretation demonstrates the capability of perceptrons to perform logical operations and lays the foundation for more complex neural network architectures.

#### Linear Decision Boundaries:
* - Perceptrons create linear decision boundaries to separate different classes in the input space.
* - The decision boundary is defined by the equation formed from the weighted sum of inputs and the bias term.
* - This linearity limits the perceptron's ability to solve problems that are not linearly separable, such as the XOR problem.



 #### Perceptrons Layers:
* - **Input layer** receives the initial data and passes it to the next layer.
* - **Hidden layers** perform computations and extract features from the input data.
* - **Output layer** produces the final prediction or classification based on the computations of the previous layers.

    * - Each layer consists of multiple perceptrons (neurons) that collectively contribute to the layer's output.
    * - The connections between layers are represented by weights, which are adjusted during training to optimize the network's performance.
    * - Bias terms are added to each perceptron to allow the activation function to be shifted, providing more flexibility in learning complex patterns.    