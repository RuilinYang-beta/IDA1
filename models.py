import torch.nn as nn          

class LinearClassifier(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)

    def forward(self, x):
        logits = self.linear(x)
        return logits