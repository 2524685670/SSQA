from channels.base_channel import BaseChannel

class IdentityChannel(BaseChannel):
    def forward(self, semantic_features):
        return semantic_features