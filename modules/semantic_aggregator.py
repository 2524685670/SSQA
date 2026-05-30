import torch
import torch.nn as nn

class SharedSemanticQueryAggregator(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_units: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_layers: int = 1,
        use_ffn: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_units = num_units
        self.num_layers = num_layers

        self.semantic_queries = nn.Parameter(
            torch.randn(num_units, hidden_dim) * 0.02
        )

        self.layers = nn.ModuleList([
            SemanticQueryLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                use_ffn=use_ffn,
            )
            for _ in range(num_layers)
        ])

        self.final_ln = nn.LayerNorm(hidden_dim)

    def forward(self, tokens, key_padding_mask=None):
        B = tokens.size(0)

        queries = self.semantic_queries.unsqueeze(0).expand(B, -1, -1)

        x = queries
        for layer in self.layers:
            x = layer(
                query_units=x,
                tokens=tokens,
                key_padding_mask=key_padding_mask,
            )

        x = self.final_ln(x)
        return x

class SemanticQueryLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_ffn: bool = True,
        ffn_mult: int = 4,
    ):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ln_q = nn.LayerNorm(hidden_dim)
        self.ln_tok = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * ffn_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * ffn_mult, hidden_dim),
                nn.Dropout(dropout),
            )

    def forward(self, query_units, tokens, key_padding_mask=None):
        q = self.ln_q(query_units)
        kv = self.ln_tok(tokens)

        attn_out, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        x = query_units + self.dropout(attn_out)

        if self.use_ffn:
            x = x + self.ffn(x)

        return x