import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class StrictPriceDataset(Dataset):

    def __init__(self, parquet_path='EXP4_Dataset.parquet'):
        self.df = pd.read_parquet(parquet_path)
        self.df = self.df.dropna(subset=['fwd_return_63d'])
        self.df['target_z'] = self.df.groupby('year')['fwd_return_63d'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-08))
        self.returns = self.df['target_z'].values
        self.percentiles = np.nanpercentile(self.returns, [10, 25, 50, 75, 90])
        print(f'Dataset loaded. {len(self.df)} clean samples.')
        print(f'Target Z-Score Percentiles: {self.percentiles}')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        raw_ohlcv = row['price_history_252d_flat'].reshape(252, 5)
        raw_ohlcv = np.nan_to_num(raw_ohlcv, nan=1e-05)
        prices = np.clip(raw_ohlcv[:, :4], 1e-05, None)
        log_rets = np.diff(np.log(prices), axis=0)
        vol = np.clip(raw_ohlcv[1:, 4:5], 0.0, None)
        log_vol = np.log1p(vol)
        RET_MEAN = np.array([-9.184704e-05, -8.718775e-05, -6.950715e-05, -6.432710e-05])
        RET_STD = np.array([0.04756972, 0.04564896, 0.04478794, 0.0470812])
        VOL_MEAN = 12.569889
        VOL_STD = 2.0833957
        log_rets = (log_rets - RET_MEAN) / RET_STD
        log_vol = (log_vol - VOL_MEAN) / VOL_STD
        features = np.concatenate([log_rets, log_vol], axis=1)[-250:]
        patches = features.reshape(50, 25)
        patches = np.nan_to_num(patches, nan=0.0)
        return {'patches': torch.tensor(patches, dtype=torch.float32), 'target': torch.tensor(row['target_z'], dtype=torch.float32), 'year': int(row['year'])}

class PriceEncoder(nn.Module):

    def __init__(self, patch_dim=25, d_model=768, n_heads=8, n_layers=4, gmm_components=5):
        super().__init__()
        self.d_model = d_model
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 51, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.recon_head = nn.Linear(d_model, patch_dim)
        self.gmm_head = nn.Linear(d_model, 3 * gmm_components)
        self.gmm_components = gmm_components

    def initialize_gmm_means(self, percentiles):
        with torch.no_grad():
            if np.isnan(percentiles).any():
                percentiles = np.array([-0.2, -0.05, 0.0, 0.05, 0.2])
            self.gmm_head.bias[self.gmm_components:2 * self.gmm_components].copy_(torch.tensor(percentiles))

    def forward(self, patches, mask_ratio=0.2):
        B, N_patches, patch_dim = patches.shape
        x = self.patch_proj(patches)
        mask = None
        if self.training and mask_ratio > 0:
            mask = torch.rand(B, N_patches, device=x.device) < mask_ratio
            x[mask] = self.mask_token.expand(B, N_patches, -1)[mask]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        out = self.transformer(x)
        cls_out = out[:, 0, :]
        patch_out = out[:, 1:, :]
        recon_patches = self.recon_head(patch_out)
        gmm_out = self.gmm_head(cls_out)
        w_logits, mu, sigma_raw = gmm_out.chunk(3, dim=-1)
        w = F.softmax(w_logits, dim=-1)
        sigma = F.softplus(sigma_raw) + 0.001
        return ((w, mu, sigma), recon_patches, mask)

class ResidualPriceDataset(Dataset):

    def __init__(self, parquet_path='EXP4_Dataset.parquet'):
        self.df = pd.read_parquet(parquet_path).dropna(subset=['fwd_return_63d'])
        self.df['target_z'] = self.df.groupby('year')['fwd_return_63d'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-08))
        self.percentiles = np.nanpercentile(self.df['target_z'].values, [10, 25, 50, 75, 90])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        raw_ohlcv = np.nan_to_num(row['price_history_252d_flat'].reshape(252, 5), nan=1e-05)
        prices = np.clip(raw_ohlcv[:, :4], 1e-05, None)
        log_rets = np.diff(np.log(prices), axis=0)
        vol = np.clip(raw_ohlcv[1:, 4:5], 0.0, None)
        log_vol = np.log1p(vol)
        close_rets = log_rets[:, 3]
        ret_1m = np.sum(close_rets[-21:])
        ret_3m = np.sum(close_rets[-63:])
        ret_6m = np.sum(close_rets[-126:])
        ret_12m = np.sum(close_rets)
        vol_1m = np.std(close_rets[-21:]) * np.sqrt(252)
        vol_12m = np.std(close_rets) * np.sqrt(252)
        eng_features = np.array([ret_1m, ret_3m, ret_6m, ret_12m, vol_1m, vol_12m])
        RET_MEAN = np.array([-9.184704e-05, -8.718775e-05, -6.950715e-05, -6.432710e-05])
        RET_STD = np.array([0.04756972, 0.04564896, 0.04478794, 0.0470812])
        VOL_MEAN = 12.569889
        VOL_STD = 2.0833957
        log_rets = (log_rets - RET_MEAN) / RET_STD
        log_vol = (log_vol - VOL_MEAN) / VOL_STD
        features = np.concatenate([log_rets, log_vol], axis=1)[-250:]
        patches = np.nan_to_num(features.reshape(50, 25), nan=0.0)
        return {'patches': torch.tensor(patches, dtype=torch.float32), 'eng_features': torch.tensor(eng_features, dtype=torch.float32), 'target': torch.tensor(row['target_z'], dtype=torch.float32), 'year': int(row['year'])}

class ResidualPriceEncoder(nn.Module):

    def __init__(self, patch_dim=25, d_model=768, n_heads=8, n_layers=4, gmm_components=5, num_eng_features=6):
        super().__init__()
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 51, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.gmm_head = nn.Sequential(nn.Linear(d_model + num_eng_features, 256), nn.GELU(), nn.Linear(256, 3 * gmm_components))
        self.gmm_components = gmm_components

    def forward(self, patches, eng_features):
        B = patches.shape[0]
        x = self.patch_proj(patches)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        out = self.transformer(x)
        cls_out = out[:, 0, :]
        fused_state = torch.cat([cls_out, eng_features], dim=1)
        gmm_out = self.gmm_head(fused_state)
        w_logits, mu, sigma_raw = gmm_out.chunk(3, dim=-1)
        return (F.softmax(w_logits, dim=-1), mu, F.softplus(sigma_raw) + 0.001)

def train_residual_encoder():
    dataset = ResidualPriceDataset()
    train_indices = dataset.df[dataset.df['year'] < 2023].index.tolist()
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=64, shuffle=True)
    device = torch.device('cuda')
    model = ResidualPriceEncoder().to(device)
    crps_fn = CRPSLoss().to(device)
    opt = AdamW(model.parameters(), lr=0.0001, weight_decay=0.001)
    for ep in range(8):
        model.train()
        for batch in train_loader:
            w, mu, sigma = model(batch['patches'].to(device), batch['eng_features'].to(device))
            loss = crps_fn(w, mu, sigma, batch['target'].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    oos_indices = dataset.df[dataset.df['year'] == 2023].index.tolist()
    loader = DataLoader(torch.utils.data.Subset(dataset, oos_indices), batch_size=128)
    results = []
    with torch.no_grad():
        for batch in loader:
            w, mu, sigma = model(batch['patches'].to(device), batch['eng_features'].to(device))
            exp_ret = torch.sum(w * mu, dim=-1).cpu().numpy()
            targets = batch['target'].cpu().numpy()
            for j in range(len(targets)):
                results.append({'pred': exp_ret[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'RESIDUAL ENCODER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

class ALSTM(nn.Module):

    def __init__(self, input_size=5, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.attn_weights = nn.Parameter(torch.randn(hidden_size, 1))
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, patches):
        B = patches.shape[0]
        x = patches.view(B, 250, 5)
        lstm_out, _ = self.lstm(x)
        scores = torch.tanh(lstm_out) @ self.attn_weights
        attn_dist = F.softmax(scores, dim=1)
        context = torch.sum(lstm_out * attn_dist, dim=1)
        pred = self.regressor(context)
        return pred

def train_alstm_baseline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training ALSTM Baseline on {device}')
    dataset = ResidualPriceDataset()
    train_indices = dataset.df[dataset.df['year'] < 2023].index.tolist()
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=64, shuffle=True)
    model = ALSTM().to(device)
    opt = AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.MSELoss()
    for ep in range(10):
        model.train()
        total_loss = 0
        for batch in train_loader:
            patches = batch['patches'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            pred = model(patches)
            loss = loss_fn(pred, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
    model.eval()
    oos_indices = dataset.df[dataset.df['year'] == 2023].index.tolist()
    loader = DataLoader(torch.utils.data.Subset(dataset, oos_indices), batch_size=128)
    results = []
    with torch.no_grad():
        for batch in loader:
            patches = batch['patches'].to(device)
            targets = batch['target'].cpu().numpy()
            preds = model(patches).cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nALSTM BASELINE | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

class PRISM_PriceEncoder(nn.Module):

    def __init__(self, input_size=5, hidden_size=64, num_layers=2, embed_dim=768):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.attn_weights = nn.Parameter(torch.randn(hidden_size, 1))
        self.projector = nn.Sequential(nn.Linear(hidden_size, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim))
        self.regressor = nn.Linear(embed_dim, 1)

    def forward(self, patches, return_embedding=False):
        B = patches.shape[0]
        x = patches.view(B, 250, 5)
        lstm_out, _ = self.lstm(x)
        scores = torch.tanh(lstm_out) @ self.attn_weights
        attn_dist = F.softmax(scores, dim=1)
        context = torch.sum(lstm_out * attn_dist, dim=1)
        embedding = self.projector(context)
        if return_embedding:
            return embedding
        pred = self.regressor(embedding)
        return pred

def train_final_price_encoder():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Final PRISM Price Encoder on {device}')
    dataset = ResidualPriceDataset()
    train_indices = dataset.df[dataset.df['year'] < 2023].index.tolist()
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=64, shuffle=True)
    model = PRISM_PriceEncoder().to(device)
    opt = AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.MSELoss()
    for ep in range(10):
        model.train()
        for batch in train_loader:
            patches = batch['patches'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            pred = model(patches)
            loss = loss_fn(pred, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    oos_indices = dataset.df[dataset.df['year'] == 2023].index.tolist()
    loader = DataLoader(torch.utils.data.Subset(dataset, oos_indices), batch_size=128)
    results = []
    with torch.no_grad():
        for batch in loader:
            patches = batch['patches'].to(device)
            targets = batch['target'].cpu().numpy()
            preds = model(patches).cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nFINAL ENCODER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    encoder_state_dict = {k: v for k, v in model.state_dict().items() if 'regressor' not in k}
    save_path = 'EXP4_ALSTM_PriceEncoder_Final.pt'
    torch.save(encoder_state_dict, save_path)
    print(f'Encoder-only weights successfully saved to: {save_path}')
    return model
import torch
import torch.nn as nn
import torch.fft
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import scipy.stats as stats
import pandas as pd

class FourierFilter(nn.Module):

    def __init__(self, seq_len, num_features):
        super().__init__()
        self.freq_len = seq_len // 2 + 1
        self.complex_weights = nn.Parameter(torch.randn(self.freq_len, num_features, 2) * 0.02)

    def forward(self, x):
        xfft = torch.fft.rfft(x, dim=1)
        weight = torch.complex(self.complex_weights[..., 0], self.complex_weights[..., 1])
        filtered_fft = xfft * weight
        x_clean = torch.fft.irfft(filtered_fft, n=x.shape[1], dim=1)
        return x + x_clean

class FG_ALSTM_Encoder(nn.Module):

    def __init__(self, input_dim=5, seq_len=250, hidden_dim=64, num_layers=2, d_model=768):
        super().__init__()
        self.fourier_gate = FourierFilter(seq_len, input_dim)
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.attention = nn.Linear(hidden_dim, 1)
        self.projector = nn.Sequential(nn.Linear(hidden_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, patches, return_embedding=False):
        B = patches.shape[0]
        x = patches.view(B, 250, 5)
        x_filtered = self.fourier_gate(x)
        lstm_out, _ = self.lstm(x_filtered)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context_vector = torch.sum(attn_weights * lstm_out, dim=1)
        embedding = self.projector(context_vector)
        if return_embedding:
            return embedding
        pred = self.regressor(embedding)
        return pred

def train_fourier_alstm(epochs=15, batch_size=64, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Fourier-Gated ALSTM on {device}...')
    dataset = ResidualPriceDataset()
    train_indices = dataset.df[dataset.df['year'] < 2023].index.tolist()
    val_indices = dataset.df[dataset.df['year'] == 2023].index.tolist()
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=128, shuffle=False)
    model = FG_ALSTM_Encoder().to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    rank_loss_fn = nn.MarginRankingLoss(margin=0.1)
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            patches = batch['patches'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            if patches.shape[0] < 2:
                continue
            pred = model(patches)
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            y_sign = torch.sign(target_i - target_j)
            loss = rank_loss_fn(pred_i, pred_j, y_sign)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            patches = batch['patches'].to(device)
            targets = batch['target'].cpu().numpy()
            preds = model(patches).cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nNOVEL FOURIER ALSTM | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    return model
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import scipy.stats as stats
import pandas as pd

class TemporalGatedConv(nn.Module):

    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.padding = dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=2, dilation=dilation, padding=dilation)
        self.gate = nn.Conv1d(in_channels, out_channels, kernel_size=2, dilation=dilation, padding=dilation)

    def forward(self, x):
        conv_out = self.conv(x)[:, :, :-self.padding]
        gate_out = torch.sigmoid(self.gate(x)[:, :, :-self.padding])
        return conv_out * gate_out

class TGCN_PriceEncoder(nn.Module):

    def __init__(self, input_dim=5, d_model=768, num_eng_features=6):
        super().__init__()
        self.proj = nn.Conv1d(input_dim, 64, kernel_size=1)
        self.layers = nn.ModuleList([TemporalGatedConv(64, 64, dilation=2 ** i) for i in range(8)])
        self.projector = nn.Sequential(nn.Linear(64 + num_eng_features, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, patches, eng_features, return_embedding=False):
        B = patches.shape[0]
        x = patches.view(B, 250, 5).transpose(1, 2)
        x = self.proj(x)
        for layer in self.layers:
            x = x + layer(x)
        final_temporal_state = x[:, :, -1]
        fused_state = torch.cat([final_temporal_state, eng_features], dim=1)
        embedding = self.projector(fused_state)
        if return_embedding:
            return embedding
        pred = self.regressor(embedding)
        return pred

def train_tgcn_encoder(epochs=15, batch_size=64, lr=0.0005):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Temporal Gated Convolutional Network (TGCN) on {device}...')
    dataset = ResidualPriceDataset()
    train_indices = dataset.df[dataset.df['year'] < 2023].index.tolist()
    val_indices = dataset.df[dataset.df['year'] == 2023].index.tolist()
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=128, shuffle=False)
    model = TGCN_PriceEncoder().to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    rank_loss_fn = nn.MarginRankingLoss(margin=0.1)
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            patches = batch['patches'].to(device)
            eng_features = batch['eng_features'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            if patches.shape[0] < 2:
                continue
            pred = model(patches, eng_features)
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            y_sign = torch.sign(target_i - target_j)
            loss = rank_loss_fn(pred_i, pred_j, y_sign)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            patches = batch['patches'].to(device)
            eng_features = batch['eng_features'].to(device)
            targets = batch['target'].cpu().numpy()
            preds = model(patches, eng_features).cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nNOVEL TGCN + MOMENTUM INJECTION | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    if ic > 0.11:
        torch.save({k: v for k, v in model.state_dict().items() if 'regressor' not in k}, 'EXP4_PriceEncoder_TGCN_SOTA.pt')
        print('🏆 TGCN SOTA weights automatically saved!')
    return model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

class FundamentalsDataset(Dataset):

    def __init__(self, data_dict):
        self.features = data_dict['features']
        self.mask = data_dict['missing_mask']
        self.sector = data_dict['sector_id']
        self.target = data_dict['target']
        self.years = data_dict['year']

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return {'features': self.features[idx], 'mask': self.mask[idx], 'sector': self.sector[idx], 'target': self.target[idx]}

class FeatureTokenizer(nn.Module):

    def __init__(self, num_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.mask_weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)

    def forward(self, x, mask_probs):
        x_emb = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        mask_emb = mask_probs.unsqueeze(-1) * self.mask_weight.unsqueeze(0)
        return x_emb + mask_emb

class PRISM_FundEncoder(nn.Module):

    def __init__(self, num_features=286, num_sectors=15, d_token=64, d_model=768, n_heads=4, n_layers=3):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.sector_embed = nn.Embedding(num_sectors, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_features + 2, d_token) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4, batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.projector = nn.Sequential(nn.Linear(d_token, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.recon_head = nn.Linear(d_token, 1)
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, features, prob_mask, sector_id, return_embedding=False):
        B = features.shape[0]
        feat_tokens = self.tokenizer(features, prob_mask)
        sec_token = self.sector_embed(sector_id).unsqueeze(1)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, sec_token, feat_tokens], dim=1) + self.pos_embed
        out = self.transformer(x)
        cls_out = out[:, 0, :]
        feat_out = out[:, 2:, :]
        embedding = self.projector(cls_out)
        if return_embedding:
            return embedding
        pred = self.regressor(embedding)
        recon = self.recon_head(feat_out).squeeze(-1)
        return (pred, recon)
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

class TabularMLP(nn.Module):

    def __init__(self, input_dim=286):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.4), nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)

def train_mlp_baseline(epochs=30, batch_size=64, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Robust MLP on {device}...')
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    model = TabularMLP(input_dim=286).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.MSELoss()
    for ep in range(epochs):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = (X_b.to(device), y_b.to(device))
            pred = model(X_b)
            loss = loss_fn(pred, y_b)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t.to(device)).cpu().numpy().flatten()
    ic, p = stats.spearmanr(preds, y_test)
    res_df = pd.DataFrame({'pred': preds, 'actual': y_test})
    p90 = res_df['pred'].quantile(0.9)
    p10 = res_df['pred'].quantile(0.1)
    top = res_df[res_df['pred'] >= p90]['actual'].mean()
    bottom = res_df[res_df['pred'] <= p10]['actual'].mean()
    print(f'\nMLP BASELINE | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    print(f'L/S Portfolio Spread: {top - bottom:+.2f} standard deviations')
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import scipy.stats as stats
import pandas as pd

class VIB_FundEncoder(nn.Module):

    def __init__(self, num_features=286, num_sectors=15, d_token=64, d_model=768, n_heads=4, n_layers=3):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.sector_embed = nn.Embedding(num_sectors, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_features + 2, d_token) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4, batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.mu_proj = nn.Linear(d_token, d_model)
        self.logvar_proj = nn.Linear(d_token, d_model)
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, features, prob_mask, sector_id, return_embedding=False):
        B = features.shape[0]
        feat_tokens = self.tokenizer(features, prob_mask)
        sec_token = self.sector_embed(sector_id).unsqueeze(1)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, sec_token, feat_tokens], dim=1) + self.pos_embed
        out = self.transformer(x)
        cls_out = out[:, 0, :]
        mu = self.mu_proj(cls_out)
        logvar = self.logvar_proj(cls_out)
        if return_embedding:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        pred = self.regressor(z)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return (pred, kl_loss.mean())

def train_vib_fundamentals(epochs=20, batch_size=64, lr=0.0003, beta=0.01):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training VIB-Transformer on {device}...')
    dataset = FundamentalsDataset(fund_dataset_dict)
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    model = VIB_FundEncoder(num_features=286, num_sectors=15).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    rank_loss_fn = nn.MarginRankingLoss(margin=0.1)
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            target = batch['target'].to(device).unsqueeze(1)
            if features.shape[0] < 2:
                continue
            pred, kl_loss = model(features, prob_mask, sector_id)
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            y_sign = torch.sign(target_i - target_j)
            loss_rank = rank_loss_fn(pred_i, pred_j, y_sign)
            loss = loss_rank + beta * kl_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            targets = batch['target'].cpu().numpy()
            mu_embed = model(features, prob_mask, sector_id, return_embedding=True)
            preds = model.regressor(mu_embed).cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nNOVEL VIB-TRANSFORMER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    return model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

class ESGDataset(Dataset):

    def __init__(self, data_dict):
        self.features = data_dict['features']
        self.mask = data_dict['missing_mask']
        self.target = data_dict['target']
        self.years = data_dict['year']

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return {'features': self.features[idx], 'mask': self.mask[idx], 'target': self.target[idx]}

class FeatureTokenizer(nn.Module):

    def __init__(self, num_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.mask_weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)

    def forward(self, x, mask_probs):
        x_emb = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        mask_emb = mask_probs.unsqueeze(-1) * self.mask_weight.unsqueeze(0)
        return x_emb + mask_emb

class PRISM_ESGEncoder(nn.Module):

    def __init__(self, num_features=126, d_token=64, d_model=768, n_heads=4, n_layers=2):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_features + 1, d_token) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4, batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.projector = nn.Sequential(nn.Linear(d_token, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.recon_head = nn.Linear(d_token, 1)
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, features, prob_mask, return_embedding=False):
        B = features.shape[0]
        feat_tokens = self.tokenizer(features, prob_mask)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, feat_tokens], dim=1) + self.pos_embed
        out = self.transformer(x)
        cls_out = out[:, 0, :]
        embedding = self.projector(cls_out)
        if return_embedding:
            return embedding
        pred = self.regressor(embedding)
        recon = self.recon_head(out[:, 1:, :]).squeeze(-1)
        return (pred, recon)

def train_esg_distillation(epochs=15, batch_size=64, lr=0.0003):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Distilled ESG Transformer on {device}...')
    teacher_preds_train = lgb_model.predict(X_train)
    distilled_dict = esg_dataset_dict.copy()
    new_targets = esg_dataset_dict['target'].clone()
    new_targets[train_mask] = torch.tensor(teacher_preds_train, dtype=torch.float32)
    distilled_dict['target'] = new_targets
    dataset = ESGDataset(distilled_dict)
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    num_features = len(feature_cols)
    model = PRISM_ESGEncoder(num_features=num_features).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    mi_weights = esg_dataset_dict['mi_weights'].to(device)
    for ep in range(epochs):
        model.train()
        total_pred, total_recon = (0, 0)
        for batch in train_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            B = features.shape[0]
            rand_mask = torch.rand(B, num_features, device=device) < 0.2
            feat_tokens = model.tokenizer(features, prob_mask)
            feat_tokens = torch.where(rand_mask.unsqueeze(-1), model.mask_token, feat_tokens)
            cls = model.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, feat_tokens], dim=1) + model.pos_embed
            out = model.transformer(x)
            pred = model.regressor(model.projector(out[:, 0, :]))
            recon = model.recon_head(out[:, 1:, :]).squeeze(-1)
            loss_pred = F.mse_loss(pred, target)
            mse_recon = F.mse_loss(recon, features, reduction='none')
            weighted_recon = mse_recon * mi_weights.unsqueeze(0)
            loss_recon = torch.where(rand_mask, weighted_recon, torch.zeros_like(weighted_recon)).sum() / (rand_mask.sum() + 1e-08)
            loss = loss_pred + loss_recon
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_pred += loss_pred.item()
            total_recon += loss_recon.item()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            targets = batch['target'].cpu().numpy()
            pred, _ = model(features, prob_mask)
            preds = pred.cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nDISTILLED ESG TRANSFORMER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    encoder_state_dict = {k: v for k, v in model.state_dict().items() if 'regressor' not in k}
    torch.save(encoder_state_dict, 'EXP6_ESGEncoder_Distilled.pt')
    print('Encoder-only weights successfully saved to: EXP6_ESGEncoder_Distilled.pt')
    return model
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import scipy.stats as stats
import pandas as pd

class GLU_Layer(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.gate = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x) * torch.sigmoid(self.gate(x))

class RankGLU(nn.Module):

    def __init__(self, num_features=126, hidden_dim=256, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(num_features, hidden_dim)
        self.glu_layers = nn.ModuleList([GLU_Layer(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(0.3)
        self.regressor = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out = self.input_proj(x)
        for glu, norm in zip(self.glu_layers, self.layer_norms):
            out = norm(out + self.dropout(glu(out)))
        pred = self.regressor(out)
        return (pred, out)

def train_rank_glu(epochs=25, batch_size=128, lr=0.0005):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training RankGLU on {device}...')
    dataset = ESGDataset(esg_dataset_dict)
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    model = RankGLU(num_features=len(feature_cols)).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    rank_loss_fn = nn.MarginRankingLoss(margin=0.15)
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            features = batch['features'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            B = features.shape[0]
            if B < 2:
                continue
            pred, _ = model(features)
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            y_sign = torch.sign(target_i - target_j)
            loss = rank_loss_fn(pred_i, pred_j, y_sign)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            targets = batch['target'].cpu().numpy()
            pred, _ = model(features)
            preds = pred.cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    p90 = res_df['pred'].quantile(0.9)
    p10 = res_df['pred'].quantile(0.1)
    top = res_df[res_df['pred'] >= p90]['actual'].mean()
    bottom = res_df[res_df['pred'] <= p10]['actual'].mean()
    print(f'\nRankGLU BASELINE | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    print(f'L/S Portfolio Spread: {top - bottom:+.2f} standard deviations')
    return model
import torch
import torch.nn as nn
import torch.nn.functional as F

class ObliviousTreeLayer(nn.Module):

    def __init__(self, num_features, depth=4):
        super().__init__()
        self.depth = depth
        self.num_leaves = 2 ** depth
        self.feature_selectors = nn.Parameter(torch.randn(depth, num_features))
        self.thresholds = nn.Parameter(torch.randn(depth))
        self.scales = nn.Parameter(torch.ones(depth))
        self.leaf_weights = nn.Parameter(torch.randn(self.num_leaves))

    def forward(self, x):
        B = x.shape[0]
        feature_weights = F.softmax(self.feature_selectors, dim=1)
        selected_features = torch.matmul(x, feature_weights.T)
        p_right = torch.sigmoid((selected_features - self.thresholds) * self.scales)
        p_left = 1.0 - p_right
        path_probs = torch.ones(B, self.num_leaves, device=x.device)
        for d in range(self.depth):
            step = 2 ** (self.depth - 1 - d)
            mask_right = torch.arange(self.num_leaves, device=x.device) // step % 2 == 1
            p_step = torch.where(mask_right, p_right[:, d:d + 1], p_left[:, d:d + 1])
            path_probs = path_probs * p_step
        return torch.matmul(path_probs, self.leaf_weights)

class MiniNODE(nn.Module):

    def __init__(self, num_features=126, num_trees=32, depth=4):
        super().__init__()
        self.trees = nn.ModuleList([ObliviousTreeLayer(num_features, depth) for _ in range(num_trees)])

    def forward(self, x):
        out = sum((tree(x) for tree in self.trees))
        return (out.unsqueeze(1), out)

def train_node_esg(epochs=25, batch_size=128, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training MiniNODE (32 Differentiable Trees) on {device}...')
    dataset = ESGDataset(esg_dataset_dict)
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    model = MiniNODE(num_features=len(feature_cols)).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    rank_loss_fn = nn.MarginRankingLoss(margin=0.1)
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            features = batch['features'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            B = features.shape[0]
            if B < 2:
                continue
            pred, _ = model(features)
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            y_sign = torch.sign(target_i - target_j)
            loss = rank_loss_fn(pred_i, pred_j, y_sign)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            targets = batch['target'].cpu().numpy()
            pred, _ = model(features)
            preds = pred.cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nMiniNODE BASELINE | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    return model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import scipy.stats as stats
import pandas as pd

class ReliabilityGatedAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_sim_proj = nn.Linear(d_model, d_model)
        self.k_rel_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        H, Dh = (self.n_heads, self.d_head)
        q = self.q_proj(x).view(B, L, H, Dh).transpose(1, 2)
        k_sim = self.k_sim_proj(x).view(B, L, H, Dh).transpose(1, 2)
        k_rel = self.k_rel_proj(x).view(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, L, H, Dh).transpose(1, 2)
        sim_scores = torch.matmul(q, k_sim.transpose(-2, -1)) / Dh ** 0.5
        S = F.softmax(sim_scores, dim=-1)
        rel_scores = torch.matmul(q, k_rel.transpose(-2, -1)) / Dh ** 0.5
        R = torch.sigmoid(rel_scores)
        A = S * R
        out = torch.matmul(A, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)

class RGT_EncoderLayer(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ReliabilityGatedAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(0.2), nn.Linear(d_model * 4, d_model))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class Novel_RGT_Encoder(nn.Module):

    def __init__(self, num_features=126, d_token=64, n_heads=4, n_layers=3):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_features + 1, d_token) * 0.02)
        self.layers = nn.ModuleList([RGT_EncoderLayer(d_token, n_heads) for _ in range(n_layers)])
        self.projector = nn.Sequential(nn.Linear(d_token, 768), nn.GELU(), nn.LayerNorm(768))
        self.regressor = nn.Linear(768, 1)

    def forward(self, features, prob_mask):
        B = features.shape[0]
        feat_tokens = self.tokenizer(features, prob_mask)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, feat_tokens], dim=1) + self.pos_embed
        for layer in self.layers:
            x = layer(x)
        embedding = self.projector(x[:, 0, :])
        pred = self.regressor(embedding)
        return (pred, embedding)

def train_novel_rgt(epochs=20, batch_size=128, lr=0.0003):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Novel Reliability-Gated Transformer on {device}...')
    dataset = ESGDataset(esg_dataset_dict)
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    model = Novel_RGT_Encoder(num_features=len(feature_cols)).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    rank_loss_fn = nn.MarginRankingLoss(margin=0.15)
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            target = batch['target'].to(device).unsqueeze(1)
            B = features.shape[0]
            if B < 2:
                continue
            rand_mask = torch.rand(B, len(feature_cols), device=device) < 0.2
            masked_features = features.clone()
            pred, _ = model(features, prob_mask)
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            y_sign = torch.sign(target_i - target_j)
            loss = rank_loss_fn(pred_i, pred_j, y_sign)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            targets = batch['target'].cpu().numpy()
            pred, _ = model(features, prob_mask)
            preds = pred.cpu().numpy().flatten()
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    print(f'\nNOVEL RGT BASELINE | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})')
    return model
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

class PRISM_TextEncoder(nn.Module):

    def __init__(self, raw_dim=384, d_model=768):
        super().__init__()
        self.proj_item1 = nn.Sequential(nn.Linear(raw_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.proj_item1a = nn.Sequential(nn.Linear(raw_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.proj_item7 = nn.Sequential(nn.Linear(raw_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.proj_news = nn.Sequential(nn.Linear(raw_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.cross_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=8, batch_first=True)
        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.regressor = nn.Sequential(nn.Linear(d_model, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x, return_embeddings=False):
        e_1 = self.proj_item1(x[:, 0, :]).unsqueeze(1)
        e_1a = self.proj_item1a(x[:, 1, :]).unsqueeze(1)
        e_7 = self.proj_item7(x[:, 2, :]).unsqueeze(1)
        e_news = self.proj_news(x[:, 3, :]).unsqueeze(1)
        modality_tokens = torch.cat([e_1, e_1a, e_7, e_news], dim=1)
        if return_embeddings:
            return modality_tokens
        B = x.shape[0]
        q = self.query_token.expand(B, -1, -1)
        attn_out, _ = self.cross_attention(query=q, key=modality_tokens, value=modality_tokens)
        pred = self.regressor(attn_out.squeeze(1))
        return pred
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
import scipy.stats as stats
import numpy as np

class DistilledTextEncoder(nn.Module):

    def __init__(self, input_dim=1536, d_model=768):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(input_dim, d_model), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.4), nn.Linear(d_model, d_model))
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, x, return_embedding=False):
        embedding = self.projector(x)
        if return_embedding:
            return embedding
        return self.regressor(embedding)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
import scipy.stats as stats
import pandas as pd
import numpy as np

class SupervisedContrastiveLoss(nn.Module):

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        features = F.normalize(features, dim=1)
        sim_matrix = torch.matmul(features, features.T) / self.temperature
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        self_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(features.shape[0]).view(-1, 1).to(features.device), 0)
        mask = mask * self_mask
        exp_logits = torch.exp(sim_matrix) * self_mask
        log_prob = sim_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-08)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-08)
        return -mean_log_prob_pos.mean()

class SRE_TextEncoder(nn.Module):

    def __init__(self, input_dim=1536, d_model=768):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(input_dim, d_model), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.3), nn.Linear(d_model, d_model))
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, x, return_embedding=False):
        embedding = self.projector(x)
        if return_embedding:
            return embedding
        return (embedding, self.regressor(embedding))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
import scipy.stats as stats
import pandas as pd
import numpy as np

class PoincareExponentialMap(nn.Module):

    def __init__(self, c=1.0):
        super().__init__()
        self.c = c

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(1e-15)
        scale = torch.tanh(np.sqrt(self.c) * norm) / (np.sqrt(self.c) * norm)
        return x * scale

class Hyperbolic_SRE(nn.Module):

    def __init__(self, input_dim=1536, d_model=768):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(input_dim, d_model), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.3), nn.Linear(d_model, d_model), PoincareExponentialMap(c=1.0))
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, x, return_embedding=False):
        embedding = self.projector(x)
        if return_embedding:
            return embedding
        return (embedding, self.regressor(embedding))