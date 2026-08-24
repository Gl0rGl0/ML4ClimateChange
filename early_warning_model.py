import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=48, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 16), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(16, 1))
        
    def forward(self, x):
        # x shape: (batch, timesteps, features)
        out, _ = self.lstm(x)
        # We take the output of the last timestep
        return self.head(out[:, -1, :]).squeeze(1) # outputs logit (B,)
