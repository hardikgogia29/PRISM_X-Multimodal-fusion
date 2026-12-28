import torch
import torch.nn as nn
import torch.nn.functional as F

class Price_enc(nn.Module):
    """
    PRISM-X Core Price Encoder
    Architecture: Simple ALSTM + Momentum Context
    Objective: Direct Pearson Correlation + Sequence Reconstruction
    """
    def __init__(self, input_size=5, hidden_size=32, d_model=768, num_mom=6):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.mom_norm = nn.BatchNorm1d(num_mom)
        
        # 768d Projection Bottleneck
        self.proj = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size + num_mom, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )
        
        # Alpha prediction head (Training only)
        self.head = nn.Linear(d_model, 1)
        
        # Macro dynamics preservation head (Training only)
        self.recon_head = nn.Linear(d_model, 251 * input_size)
        
    def forward(self, x_seq, mom_features):
        _, (hn, _) = self.lstm(x_seq)
        context = hn[-1] # Extract final hidden state
        
        mom_norm = self.mom_norm(mom_features)
        fused = torch.cat([context, mom_norm], dim=1)
        
        z_P = self.proj(fused)
        
        # In eval/inference mode, we just want the frozen 768d embedding
        if not self.training:
            return z_P
            
        pred = self.head(z_P).squeeze(-1)
        recon = self.recon_head(z_P).view(-1, 251, 5)
        
        return pred, z_P, recon

def pearson_correlation_loss(y_pred, y_true):
    """
    Directly maximizes the cross-sectional Information Coefficient (IC).
    """
    pred_z = (y_pred - y_pred.mean()) / (y_pred.std() + 1e-8)
    true_z = (y_true - y_true.mean()) / (y_true.std() + 1e-8)
    return 1.0 - torch.mean(pred_z * true_z)
