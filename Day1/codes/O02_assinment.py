'''
Hello, this is a basic PyTorch script.
Each model has 1 input, and learns to extract formula for converting celsius to fahrenheit.
z = w.x + b
# where w is the weight, x is the input, and b is the bias.
F = 3 * C + 100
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
    [[40.0], [70.0], [100.0], [130.0], [160.0], [175.0], [190.0], [211.0], [400.0]],
    dtype=torch.float32,
    device=device
)
