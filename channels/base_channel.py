import torch.nn as nn

class BaseChannel(nn.Module):
    def forward(self, semantic_features):
        raise NotImplementedError