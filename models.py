import torch.nn as nn          

class LinearClassifier(nn.Module):
    def __init__(self, d_in, d_out=1):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)

    def forward(self, x):
        logits = self.linear(x)
        return logits
    
class FeedForwardNet(nn.Module):
    def __init__(self, d_in, d_out=1, p=0.2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(d_in, 2048),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(64, d_out)  # scalar output
        )

    def forward(self, x):
        return self.model(x)
