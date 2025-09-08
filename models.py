import torch.nn as nn          

class LinearClassifier(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        # Question: How is the weight initialized?
        # TODO: handle the bias as an additional feature
        self.linear = nn.Linear(d_in, d_out)

    def forward(self, x):
        logits = self.linear(x)
        return logits