"""
Reliability-Gated Transformer (RGT) for Sparse Tabular Representation Learning.

This module implements the canonical architecture for the AAAI-27 submission:
"Reliability-Gated Attention: Structured Missingness Priors for Tabular Representation Learning"

Core idea: In tabular domains where missingness is informative (MNAR), we condition
attention gates on P(missing | subpopulation) to produce embeddings that are robust
in the sparse-data regime.

Architecture:
    1. FeatureTokenizer: Projects each scalar feature into d_token dims,
       with an additive missingness embedding from the probabilistic mask.
    2. ReliabilityGatedAttention: Dual-stream attention where:
       S = softmax(Q @ K_sim) -- standard similarity distribution
       R = sigmoid(Q @ K_rel) -- reliability gate (bounded 0-1)
       A = S * R              -- gated attention (information bottleneck)
    3. RGT_EncoderLayer: Pre-norm Transformer block using ReliabilityGatedAttention.
    4. RGT_Encoder: Full encoder producing a 768-dim embedding from the [CLS] token.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    """
    Converts each scalar feature into a d_token-dimensional embedding,
    with an additive term encoding the probabilistic missingness mask.

    For feature i with value x_i and missingness probability m_i:
        token_i = x_i * W_feat[i] + b[i] + m_i * W_mask[i]

    The mask embedding allows the downstream attention layers to
    "see" the reliability of each feature before computing attention.
    """

    def __init__(self, num_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.mask_weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)

    def forward(self, x: torch.Tensor, mask_probs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, F) -- scaled feature values
            mask_probs: (B, F) -- P(missing | size_decile) for each feature
        Returns:
            (B, F, d_token) -- per-feature token embeddings
        """
        x_emb = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        mask_emb = mask_probs.unsqueeze(-1) * self.mask_weight.unsqueeze(0)
        return x_emb + mask_emb


class ReliabilityGatedAttention(nn.Module):
    """
    Dual-stream multi-head attention with a learned reliability gate.

    Standard attention computes A = softmax(QK/sqrt(d)).
    We split the key projection into two streams:
        K_sim: for computing similarity (what features are related?)
        K_rel: for computing reliability (should I trust this feature?)

    The final attention is: A = S * R, where:
        S = softmax(Q @ K_sim^T / sqrt(d))  -- sums to 1 (similarity distribution)
        R = sigmoid(Q @ K_rel^T / sqrt(d))  -- bounded [0,1] (reliability gate)

    This creates an information bottleneck: even if a feature is highly
    similar to the query, it can be gated out if the model learns it is
    unreliable (e.g., because it was imputed from a heavily-missing column).

    Difference from Qwen gated attention (Qiu et al., NeurIPS 2025):
        Qwen's gate is a learned, query-dependent scalar that improves
        training dynamics. Our gate is explicitly conditioned on a structured
        missingness prior via the FeatureTokenizer -- the K_rel stream sees
        the prob_mask embedding and learns to gate based on data quality,
        not just computational convenience.
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_sim_proj = nn.Linear(d_model, d_model)
        self.k_rel_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, return_gate: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, D) -- input token sequence
            return_gate: if True, also return R matrix for diagnostics
        Returns:
            out: (B, L, D) -- output token sequence
            R: (B, H, L, L) -- reliability gate values (only if return_gate=True)
        """
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head

        q = self.q_proj(x).view(B, L, H, Dh).transpose(1, 2)
        k_sim = self.k_sim_proj(x).view(B, L, H, Dh).transpose(1, 2)
        k_rel = self.k_rel_proj(x).view(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, L, H, Dh).transpose(1, 2)

        # 1. Similarity Distribution (sums to 1)
        sim_scores = torch.matmul(q, k_sim.transpose(-2, -1)) / (Dh ** 0.5)
        S = F.softmax(sim_scores, dim=-1)

        # 2. Reliability Gate (bounded 0 to 1)
        rel_scores = torch.matmul(q, k_rel.transpose(-2, -1)) / (Dh ** 0.5)
        R = torch.sigmoid(rel_scores)

        # 3. Gated Attention (Information Bottleneck)
        A = S * R

        # 4. Output Projection
        out = torch.matmul(A, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(out)

        if return_gate:
            return out, R
        return out


class RGT_EncoderLayer(nn.Module):
    """Pre-LayerNorm Transformer block using ReliabilityGatedAttention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ReliabilityGatedAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(
        self, x: torch.Tensor, return_gate: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_gate:
            attn_out, R = self.attn(self.norm1(x), return_gate=True)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, R
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RGT_Encoder(nn.Module):
    """
    Full Reliability-Gated Transformer encoder for sparse tabular data.

    Input: (features, prob_mask) pair
    Output: 768-dim embedding (via [CLS] token) or scalar prediction

    The encoder:
        1. Tokenizes each feature with missingness-aware embeddings
        2. Prepends a [CLS] token
        3. Adds learned positional embeddings
        4. Passes through N layers of ReliabilityGatedAttention
        5. Projects the [CLS] representation to 768 dimensions
    """

    def __init__(
        self,
        num_features: int = 126,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        embed_dim: int = 768,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_features = num_features
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_features + 1, d_token) * 0.02
        )

        self.layers = nn.ModuleList(
            [RGT_EncoderLayer(d_token, n_heads, dropout) for _ in range(n_layers)]
        )

        self.projector = nn.Sequential(
            nn.Linear(d_token, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )
        self.regressor = nn.Linear(embed_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        prob_mask: torch.Tensor,
        return_embedding: bool = False,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            features: (B, F) -- scaled feature values
            prob_mask: (B, F) -- P(missing | size_decile) for each feature
            return_embedding: if True, return 768-dim embedding instead of prediction
            return_gate: if True, also return R matrices from all layers

        Returns:
            pred or embedding: (B, 1) or (B, 768)
            gate_matrices: list of (B, H, L, L) tensors (only if return_gate=True)
        """
        B = features.shape[0]
        feat_tokens = self.tokenizer(features, prob_mask)
        cls = self.cls_token.expand(B, -1, -1)

        x = torch.cat([cls, feat_tokens], dim=1) + self.pos_embed

        gate_matrices = []
        for layer in self.layers:
            if return_gate:
                x, R = layer(x, return_gate=True)
                gate_matrices.append(R)
            else:
                x = layer(x)

        embedding = self.projector(x[:, 0, :])

        if return_gate:
            if return_embedding:
                return embedding, gate_matrices
            return self.regressor(embedding), gate_matrices

        if return_embedding:
            return embedding

        return self.regressor(embedding)
