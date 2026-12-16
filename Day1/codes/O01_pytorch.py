'''

pytorch installation steps:
1. nvidia-smi: Check the status of NVIDIA GPU and its memory usage
1.1 Create a virtual environment : pythom -m venv cdacvenv
1.2 Activate ven : ~/cdacvenv/scripts/activate.bat / activate.psl
2. Install PyTorch: pip install torch torchvision torchaudio 
3. Verify installation: python -c "import torch; print(torch.__version__)"
4. Check the system architecture (32-bit or 64-bit) : python -c "import struct; print(struct.calcsize('P') * 8)"
'''

'''
what is PyTorch? 
- PyTorch is an open-source deep learning framework developed by Facebook's AI Research lab.
- It provides a flexible and efficient platform for building and training neural networks, supporting both CPU and GPU computations.
- It is widely used in both academia and industry for research and production purposes due to its dynamic computation graph and ease of use.
'''

'''
What is a tensor in PyTorch?
- A tensor is a multi-dimensional array used to represent data in PyTorch.
- Tensors are similar to NumPy arrays but can also be used on GPUs to accelerate computing.
- They are the fundamental building blocks for creating and manipulating neural networks in PyTorch.
'''

import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# print torch version
print(torch.__version__)

# create a celsius tensor
celsius = torch.tensor(
    [[-20.0], [-10.0], [0.0], [10.0], [20.0], [25.0], [30.0], [37.0], [100.0]], 
                dtype=torch.float32, 
                device=device
                )

fahrenheit = torch.tensor(
    [[-4.0], [14.0], [32.0], [50.0], [68.0], [77.0], [86.0], [98.6], [212.0]],
    dtype=torch.float32,
    device=device
)

# 1 input feature -> 1 output value (learns weight w and bias b)
model = nn.Linear(in_features=1, out_features=1)
model.to(device)

loss_fn = nn.MSELoss() # Mean Squared Error loss for regression tasks
optimizer = torch.optim.SGD(model.parameters(), lr=0.0001) # Stochastic Gradient Descent optimizer

# Train the model
for epoch in range(1, 50000):  # number of training iterations
    # step 1 clean the previous gradients
    optimizer.zero_grad()

    # step 2 forward pass: compute predicted y by passing x to the model
    prediction = model(celsius)

    # step 3 Compute the loss
    loss = loss_fn(prediction, fahrenheit)

    # step 4 Compute gradients
    loss.backward()

    # step 5 Update weight and bias
    optimizer.step()

    if epoch % 1000 ==0:
        print(f"Epoch {epoch:4d} | Loss: {loss.item():.6f}")


# Inspect learned parameters
learned_w = model.weight.item()
learned_b = model.bias.item()
print(f"\nLearned equation: F = {learned_w:.4f} * C + {learned_b:.4f}")
print("The for mula expected F = 1.8 * C + 32")

# Test on an unseen value (40°C should be 104.0°F)
model.eval()

 # torch.no_grad() context is used to disable gradient calculation for inference, which reduces memory usage and speeds up computations.
with torch.no_grad():
    test_celsius = torch.tensor([[40.0]], dtype=torch.float32, device=device)
    expected_fahrenheit = torch.tensor([[104.0]], dtype=torch.float32, device=device)
    predicted_fahrenheit = model(test_celsius)
    print(f"Predicted Fahrenheit for 40°C: {predicted_fahrenheit.item():.2f}")
    print(f"The expected value is {expected_fahrenheit.item():.2f}")




    