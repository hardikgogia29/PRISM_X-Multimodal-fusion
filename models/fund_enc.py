import torch
import torch.nn as nn
import torch.nn.functional as F

class TabResNetBlock(nn.Module):
    def __init__(self, d_main, d_hidden, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(d_main),
            nn.Linear(d_main, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_main),
            nn.BatchNorm1d(d_main)
        )
    def forward(self, x):
        return F.gelu(x + self.block(x))

class Universal_FundEncoder(nn.Module):
    """
    Universal Fundamentals Encoder for PRISM-X.
    Trained via Masked Autoencoding (MAE) to act as a semantically queryable,
    alpha-rich, and sector-aware 768d latent representation for an LLM adapter.
    """
    def __init__(self, input_size=143, d_model=768, num_sectors=15):
        super().__init__()
        
        self.proj = nn.Linear(input_size, 256)
        
        # Robust Tabular Backbone
        self.blocks = nn.ModuleList([
            TabResNetBlock(256, 512) for _ in range(3)
        ])
        
        # 768d Universal Bottleneck
        self.to_z = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model)
        )
        
        # Multi-Task Probing Heads (Used during pretraining)
        self.alpha_head = nn.Linear(d_model, 1)
        self.sector_head = nn.Linear(d_model, num_sectors)
        self.recon_head = nn.Linear(d_model, input_size)
        
    def forward(self, x, return_embedding=False):
        h = self.proj(x)
        for block in self.blocks:
            h = block(h)
            
        z_F = self.to_z(h)
        
        if return_embedding:
            return z_F
            
        alpha_pred = self.alpha_head(z_F).squeeze(-1)
        sector_pred = self.sector_head(z_F)
        recon = self.recon_head(z_F)
        
        return alpha_pred, sector_pred, recon, z_F
