### Single LAyer ANN.
* 1. Neural Network and its applications, single layer neural network
* 2. Activation functions: Sigmoid, ReLU, Tanh
* 3. Overview of Backpropagation of error

#### Implementation of single layer neural network with different activation functions.

#### Already Aware Features.
* 1. Classic ML (Linear Regression, Logistic Regression, Decision Trees, SVM, KNN, gradient boosting)
* 2. Data Analytics (Exploratory Data Analysis, Feature Engineering, Data Preprocessing) 

#### ML vs DL 
1. ML is domain engineered, shallow decision-making, while DL is data-driven.
Neural Networks (NN) learn hierarchical representations of data, where each layer captures increasingly abstract features.

#### Where DNNs win and where tabular/classical ML win?
- DNNs excel in tasks involving unstructured data such as images, audio, and text, where hierarchical feature learning is crucial.
- Classical ML methods often perform better on tabular data with well-defined features and smaller datasets.

#### SLNN
- Single Layer Neural Network (SLNN) consists of an input layer and an output layer with no hidden layers.
Also called a perceptron.
- It can be used for binary classification tasks where the output is either 0 or 1.
- The output is typically obtained by applying an activation function such as the sigmoid function to the weighted sum of inputs.
Mathematically, it can be represented as:
    y = f(w1*x1 + w2*x2 + ... + wn*xn + b)
 - where f is the activation function, wi are the weights, xi are the input features, and b is the bias term.