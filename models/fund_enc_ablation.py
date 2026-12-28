# CELL 1: Dynamic Fundamentals Extraction
import os
import duckdb
import pandas as pd
import numpy as np

DATA_DIR = "/home/kunal/hardik/ai_training_dataset_clean"
FUND_PATH = os.path.join(DATA_DIR, "3_Fundamentals_Master.parquet")
PRICE_INDEX_PATH = "/home/kunal/hardik/EXP4/EXP4_Dataset.parquet"

print("1. Loading the aligned 3,831 Golden Rows from Price Encoder...")
# Only load columns that physically exist on disk
index_df = pd.read_parquet(PRICE_INDEX_PATH, columns=['symbol', 'year', 'fwd_return_63d'])

# Recreate the market-neutral target_z score we used in EXP4
index_df['target_z'] = index_df.groupby('year')['fwd_return_63d'].transform(
    lambda x: (x - x.mean()) / (x.std() + 1e-8)
)

con = duckdb.connect()
con.register('index_df', index_df)

print("2. Scanning Fundamentals schema for all numeric columns...")
schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{FUND_PATH}')").fetchdf()

valid_types = ['DOUBLE', 'FLOAT', 'BIGINT', 'INTEGER', 'HUGEINT']
numeric_cols = schema_df[schema_df['column_type'].isin(valid_types)]['column_name'].tolist()

exclude_list = ['cik', 'year', 'period']
feature_cols = [c for c in numeric_cols if c.lower() not in exclude_list]

print(f"Found {len(feature_cols)} numeric fundamental features!")

feature_select_string = ",\n        ".join([f'f."{col}"' for col in feature_cols])

print("3. Executing join to extract all features...")
query = f"""
    SELECT 
        i.symbol, 
        i.year,
        i.target_z,
        i.fwd_return_63d,
        {feature_select_string}
    FROM index_df i
    INNER JOIN read_parquet('{FUND_PATH}') f 
        ON i.symbol = f.symbol AND CAST(i.year AS VARCHAR) = SUBSTRING(CAST(f.date AS VARCHAR), 1, 4)
"""

fund_df = con.execute(query).fetchdf()
fund_df = fund_df.drop_duplicates(subset=['symbol', 'year'], keep='last')

print(f"Total Aligned Rows: {len(fund_df)}")
display(fund_df.head(3))
# CELL
# CELL 1.5 (Updated): Adding YoY Growth, Sector, AND Market Cap
print("1. Fetching trailing (t-1) fundamentals, Sector, and Market Cap...")

META_PATH = os.path.join(DATA_DIR, "1_Company_Metadata.parquet")

query_t1 = f"""
    SELECT 
        i.symbol, 
        i.year,
        m.sector,
        m.marketCap,  -- WE FOUND IT!
        {feature_select_string}
    FROM index_df i
    LEFT JOIN read_parquet('{FUND_PATH}') f 
        ON i.symbol = f.symbol AND CAST(i.year - 1 AS VARCHAR) = SUBSTRING(CAST(f.date AS VARCHAR), 1, 4)
    LEFT JOIN read_parquet('{META_PATH}') m
        ON i.symbol = m.symbol
"""
fund_t1_df = con.execute(query_t1).fetchdf()

# Merge Sector and Market Cap back into our main dataframe
fund_df['sector'] = fund_t1_df['sector'].fillna("Unknown")
fund_df['sector_id'] = fund_df['sector'].astype('category').cat.codes
fund_df['marketCap'] = fund_t1_df['marketCap'] # Add Market Cap

num_sectors = fund_df['sector_id'].nunique()
print(f"Extracted {num_sectors} unique sectors.")

# Clean up duplicates
fund_t1_df = fund_t1_df.drop_duplicates(subset=['symbol', 'year'], keep='last')
fund_t1_df = fund_t1_df.set_index(['symbol', 'year'])
current_fund = fund_df.set_index(['symbol', 'year'])[feature_cols]

print("2. Computing Year-over-Year (YoY) Deltas...")
yoy_df = (current_fund - fund_t1_df[feature_cols]) / (fund_t1_df[feature_cols].abs() + 1e-5)
yoy_df.columns = [f"{col}_YoY" for col in feature_cols]
yoy_df = yoy_df.reset_index()

fund_df_expanded = pd.merge(fund_df, yoy_df, on=['symbol', 'year'], how='inner')

absolute_features = feature_cols.copy()
yoy_features = yoy_df.columns.drop(['symbol', 'year']).tolist()
all_features = absolute_features + yoy_features

print(f"Expanded Feature Space: {len(absolute_features)} Absolute + {len(yoy_features)} YoY Growth = {len(all_features)} Total Features!")

fund_df = fund_df_expanded
feature_cols = all_features

# CELL
# CELL 2: Tabular Preprocessing & Probabilistic Missingness Masking
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import QuantileTransformer
import torch
import numpy as np
import pandas as pd

exclude_cols = ['symbol', 'year', 'target_z', 'fwd_return_63d', 'sector', 'sector_id', 'marketCap']
feature_cols = [c for c in fund_df.columns if c not in exclude_cols]

print(f"Processing {len(feature_cols)} accounting features...")

print("Calculating Market-Cap Conditional Missingness Probabilities...")
# Handle any missing marketCaps with the median
fund_df['marketCap_clean'] = fund_df['marketCap'].fillna(fund_df['marketCap'].median())

# Group companies into 10 size deciles (0 = Micro, 9 = Mega)
fund_df['size_decile'] = pd.qcut(fund_df['marketCap_clean'], q=10, labels=False, duplicates='drop')

prob_mask_list = []
for idx, row in fund_df.iterrows():
    decile = row['size_decile']
    company_mask = []
    
    for col in feature_cols:
        if not pd.isna(row[col]):
            company_mask.append(1.0)
        else:
            # P(Missing | Decile)
            decile_missing_rate = fund_df[fund_df['size_decile'] == decile][col].isna().mean()
            company_mask.append(decile_missing_rate)
            
    prob_mask_list.append(company_mask)

probabilistic_mask = np.array(prob_mask_list, dtype=np.float32)

print("Applying Quantile Transformation...")
imputed_features = fund_df[feature_cols].apply(lambda x: pd.to_numeric(x, errors='coerce').fillna(x.median()), axis=0)

scaler = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=42)
scaled_features = scaler.fit_transform(imputed_features)

print("Computing Mutual Information Weights (IWM)...")
train_mask = fund_df['year'] < 2023
X_train_mi = scaled_features[train_mask]
y_train_mi = fund_df[train_mask]['target_z'].values

mi_scores = mutual_info_regression(X_train_mi, y_train_mi, random_state=42)
mi_weights = (mi_scores / (np.max(mi_scores) + 1e-8)) + 0.1
mi_weights_tensor = torch.tensor(mi_weights, dtype=torch.float32)

mi_df = pd.DataFrame({'Feature': feature_cols, 'MI_Score': mi_scores}).sort_values('MI_Score', ascending=False)
print("\nTop 10 Most Predictive Fundamental Features:")
display(mi_df.head(10))

fund_dataset_dict = {
    'symbol': fund_df['symbol'].values,
    'year': fund_df['year'].values,
    'sector_id': torch.tensor(fund_df['sector_id'].values, dtype=torch.long),
    'features': torch.tensor(scaled_features, dtype=torch.float32),
    'missing_mask': torch.tensor(probabilistic_mask, dtype=torch.float32), 
    'target': torch.tensor(fund_df['target_z'].values, dtype=torch.float32),
    'mi_weights': mi_weights_tensor
}

# CELL
# CELL 3: Feature Tokenizer and Tabular Transformer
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
        
    def __len__(self): return len(self.target)
    
    def __getitem__(self, idx):
        return {
            'features': self.features[idx],
            'mask': self.mask[idx],
            'sector': self.sector[idx],
            'target': self.target[idx]
        }

class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, d_token):
        super().__init__()
        # Each feature gets its own specific Weight and Bias to project into d_token space
        self.weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        
        # Separate projection for the Probabilistic Mask
        self.mask_weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        
    def forward(self, x, mask_probs):
        # Token_j = x_j * W_j + b_j + P(missing)_j * M_j
        x_emb = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0) 
        mask_emb = mask_probs.unsqueeze(-1) * self.mask_weight.unsqueeze(0)         
        return x_emb + mask_emb

class PRISM_FundEncoder(nn.Module):
    def __init__(self, num_features=286, num_sectors=15, d_token=64, d_model=768, n_heads=4, n_layers=3):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.sector_embed = nn.Embedding(num_sectors, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        
        # Sequence length: 286 features + 1 sector + 1 CLS = 288 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, num_features + 2, d_token) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token*4,
            batch_first=True, norm_first=True, activation='gelu'
        )
        # Tabular data usually requires slightly deeper, narrower transformers
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Final Projection to unified PRISM 768d space
        self.projector = nn.Sequential(
            nn.Linear(d_token, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )
        
        # Dual Heads
        self.recon_head = nn.Linear(d_token, 1) # Reconstructs the 1D feature
        self.regressor = nn.Linear(d_model, 1)  # Predicts target
        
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
        if return_embedding: return embedding
            
        pred = self.regressor(embedding)
        recon = self.recon_head(feat_out).squeeze(-1)         
        return pred, recon

# Test instantiation
dummy_model = PRISM_FundEncoder(num_features=286, num_sectors=fund_df['sector_id'].nunique())
print("Tabular Transformer compiled successfully!")

# CELL
# CELL 4 (Updated): Safe Training Loop
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import scipy.stats as stats
import pandas as pd

def train_fundamentals_encoder(epochs=15, batch_size=64, lr=3e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Tabular Transformer on {device}")
    
    dataset = FundamentalsDataset(fund_dataset_dict)
    
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    
    model = PRISM_FundEncoder(num_features=286, num_sectors=fund_df['sector_id'].nunique()).to(device)
    model.mask_token = nn.Parameter(torch.randn(1, 1, 64, device=device) * 0.02)
    
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    mi_weights = fund_dataset_dict['mi_weights'].to(device)
    
    for ep in range(epochs):
        model.train()
        total_pred, total_recon = 0, 0
        
        for batch in train_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            
            # ── FIX 1: Safely clamp any -1 sector IDs to 0 ──
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            
            target = batch['target'].to(device).unsqueeze(1)
            B = features.shape[0]
            
            rand_mask = torch.rand(B, 286, device=device) < 0.2
            feat_tokens = model.tokenizer(features, prob_mask)
            
            # ── FIX 2: Use torch.where instead of GPU boolean indexing ──
            feat_tokens = torch.where(rand_mask.unsqueeze(-1), model.mask_token, feat_tokens)
            
            sec_token = model.sector_embed(sector_id).unsqueeze(1)
            cls = model.cls_token.expand(B, -1, -1)
            
            x = torch.cat([cls, sec_token, feat_tokens], dim=1) + model.pos_embed
            out = model.transformer(x)
            
            pred = model.regressor(model.projector(out[:, 0, :]))
            recon = model.recon_head(out[:, 2:, :]).squeeze(-1)
            
            loss_pred = F.mse_loss(pred, target)
            mse_recon = F.mse_loss(recon, features, reduction='none') 
            weighted_recon = mse_recon * mi_weights.unsqueeze(0)
            
            # Use torch.where for safe loss masking as well
            loss_recon = torch.where(rand_mask, weighted_recon, torch.zeros_like(weighted_recon)).sum() / (rand_mask.sum() + 1e-8)
            
            loss = loss_pred + loss_recon
            
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            
            total_pred += loss_pred.item()
            total_recon += loss_recon.item()
            
        sched.step()
        print(f"Epoch {ep+1:02d} | Pred Loss: {total_pred/len(train_loader):.4f} | Recon (IWM): {total_recon/len(train_loader):.4f}")
        
    # ── 2023 Out-of-Sample Evaluation ──
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            targets = batch['target'].cpu().numpy()
            
            feat_tokens = model.tokenizer(features, prob_mask)
            sec_token = model.sector_embed(sector_id).unsqueeze(1)
            cls = model.cls_token.expand(targets.shape[0], -1, -1)
            
            x = torch.cat([cls, sec_token, feat_tokens], dim=1) + model.pos_embed
            out = model.transformer(x)
            
            preds = model.regressor(model.projector(out[:, 0, :])).cpu().numpy().flatten()
            
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
                
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    
    p90 = res_df['pred'].quantile(0.90)
    p10 = res_df['pred'].quantile(0.10)
    top = res_df[res_df['pred'] >= p90]['actual'].mean()
    bottom = res_df[res_df['pred'] <= p10]['actual'].mean()
    
    print(f"\nFUNDAMENTALS ENCODER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})")
    print(f"L/S Portfolio Spread: {(top - bottom):+.2f} standard deviations")
    
    encoder_state_dict = {k: v for k, v in model.state_dict().items() if 'regressor' not in k}
    torch.save(encoder_state_dict, "EXP5_FundamentalsEncoder_Final.pt")
    print("Encoder-only weights successfully saved to: EXP5_FundamentalsEncoder_Final.pt")
    
    return model

fund_enc = train_fundamentals_encoder(epochs=15)

# CELL
!pip install lightgbm
# CELL
# CELL 5: The Ultimate Tabular Baseline (LightGBM)
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.stats as stats

print("--- Preparing Data for LightGBM Baseline ---")
# Extract data from our unified tensor dictionary
features_np = fund_dataset_dict['features'].numpy()
targets_np = fund_dataset_dict['target'].numpy()
years_np = fund_dataset_dict['year']

# Strict Temporal Split (Train: 2020-2022, Test: 2023)
train_mask = years_np < 2023
test_mask = years_np == 2023

X_train, y_train = features_np[train_mask], targets_np[train_mask]
X_test, y_test = features_np[test_mask], targets_np[test_mask]

# Create LightGBM datasets
train_data = lgb.Dataset(X_train, label=y_train)

# Set up parameters heavily optimized for financial tabular data
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'max_depth': 6,
    'feature_fraction': 0.8, # Randomly select 80% of features per tree to prevent overfitting
    'min_data_in_leaf': 50,  # Prevents fitting to noisy financial outliers
    'verbose': -1,
    'random_state': 42
}

print("Training LightGBM Regressor on 286 Fundamental Features...")
# Train the model
lgb_model = lgb.train(
    params,
    train_data,
    num_boost_round=200
)

print("Evaluating strictly on 2023 Out-of-Sample...")
# Predict on 2023 test set
lgb_preds = lgb_model.predict(X_test)

# Calculate Rank IC
ic_lgb, p_val_lgb = stats.spearmanr(lgb_preds, y_test)

# Calculate L/S Portfolio Spread
res_df = pd.DataFrame({'pred': lgb_preds, 'actual': y_test})
p90 = res_df['pred'].quantile(0.90)
p10 = res_df['pred'].quantile(0.10)
top = res_df[res_df['pred'] >= p90]['actual'].mean()
bottom = res_df[res_df['pred'] <= p10]['actual'].mean()

print(f"\nLIGHTGBM BASELINE | 2023 OOS Rank IC: {ic_lgb:+.4f} (p={p_val_lgb:.3f})")
print(f"L/S Portfolio Spread: {(top - bottom):+.2f} standard deviations")

print("-" * 50)
if ic_lgb < 0.0960:
    print("🏆 VERDICT: PRISM Tabular Transformer WINS! You officially beat the LightGBM industry standard.")
else:
    print("🌲 VERDICT: LightGBM wins. The decision trees are too strong.")

# CELL
# CELL 6: Deep Learning Baseline #2 (Robust MLP)
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

class TabularMLP(nn.Module):
    def __init__(self, input_dim=286):
        super().__init__()
        # We use heavy regularization (BatchNorm + Dropout) to prevent overfitting financial noise
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.4),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        return self.net(x)

def train_mlp_baseline(epochs=30, batch_size=64, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Robust MLP on {device}...")
    
    # We use the exact same temporal split arrays from Cell 5
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = TabularMLP(input_dim=286).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.MSELoss()
    
    for ep in range(epochs):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            pred = model(X_b)
            loss = loss_fn(pred, y_b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            
    # --- 2023 Out-of-Sample Evaluation ---
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t.to(device)).cpu().numpy().flatten()
        
    ic, p = stats.spearmanr(preds, y_test)
    
    res_df = pd.DataFrame({'pred': preds, 'actual': y_test})
    p90 = res_df['pred'].quantile(0.90)
    p10 = res_df['pred'].quantile(0.10)
    top = res_df[res_df['pred'] >= p90]['actual'].mean()
    bottom = res_df[res_df['pred'] <= p10]['actual'].mean()
    
    print(f"\nMLP BASELINE | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})")
    print(f"L/S Portfolio Spread: {(top - bottom):+.2f} standard deviations")

train_mlp_baseline()

# CELL
# CELL 7: Knowledge Distillation (The Teacher-Student Paradigm)
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

def train_distillation_encoder(epochs=15, batch_size=64, lr=3e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Distilled Tabular Transformer on {device}...")
    
    # 1. The Teacher: Generate LightGBM predictions on the ENTIRE training set
    teacher_preds_train = lgb_model.predict(X_train)
    
    # 2. Overwrite the Training Targets with the Teacher Signal
    distilled_dict = fund_dataset_dict.copy()
    new_targets = fund_dataset_dict['target'].clone()
    
    # We ONLY replace the training labels. 
    # The 2023 testing labels remain the REAL market returns for honest evaluation.
    new_targets[train_mask] = torch.tensor(teacher_preds_train, dtype=torch.float32)
    distilled_dict['target'] = new_targets
    
    dataset = FundamentalsDataset(distilled_dict)
    
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    
    # 3. The Student: Our Tabular Transformer
    model = PRISM_FundEncoder(num_features=286, num_sectors=fund_df['sector_id'].nunique()).to(device)
    model.mask_token = nn.Parameter(torch.randn(1, 1, 64, device=device) * 0.02)
    
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    mi_weights = fund_dataset_dict['mi_weights'].to(device)
    
    for ep in range(epochs):
        model.train()
        total_pred, total_recon = 0, 0
        
        for batch in train_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            
            # --- THE MAGIC: The target is now the smooth LightGBM signal! ---
            target = batch['target'].to(device).unsqueeze(1) 
            
            B = features.shape[0]
            rand_mask = torch.rand(B, 286, device=device) < 0.2
            feat_tokens = model.tokenizer(features, prob_mask)
            feat_tokens = torch.where(rand_mask.unsqueeze(-1), model.mask_token, feat_tokens)
            
            sec_token = model.sector_embed(sector_id).unsqueeze(1)
            cls = model.cls_token.expand(B, -1, -1)
            
            x = torch.cat([cls, sec_token, feat_tokens], dim=1) + model.pos_embed
            out = model.transformer(x)
            
            pred = model.regressor(model.projector(out[:, 0, :]))
            recon = model.recon_head(out[:, 2:, :]).squeeze(-1)
            
            loss_pred = F.mse_loss(pred, target)
            mse_recon = F.mse_loss(recon, features, reduction='none') 
            weighted_recon = mse_recon * mi_weights.unsqueeze(0)
            loss_recon = torch.where(rand_mask, weighted_recon, torch.zeros_like(weighted_recon)).sum() / (rand_mask.sum() + 1e-8)
            
            loss = loss_pred + loss_recon
            
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            
            total_pred += loss_pred.item()
            total_recon += loss_recon.item()
            
        sched.step()
        
    # --- 2023 Out-of-Sample Evaluation ---
    model.eval()
    results = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            
            # We evaluate against the REAL target_z from the market, not LightGBM!
            targets = batch['target'].cpu().numpy() 
            
            feat_tokens = model.tokenizer(features, prob_mask)
            sec_token = model.sector_embed(sector_id).unsqueeze(1)
            cls = model.cls_token.expand(targets.shape[0], -1, -1)
            
            x = torch.cat([cls, sec_token, feat_tokens], dim=1) + model.pos_embed
            out = model.transformer(x)
            
            preds = model.regressor(model.projector(out[:, 0, :])).cpu().numpy().flatten()
            
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
                
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    
    p90 = res_df['pred'].quantile(0.90)
    p10 = res_df['pred'].quantile(0.10)
    top = res_df[res_df['pred'] >= p90]['actual'].mean()
    bottom = res_df[res_df['pred'] <= p10]['actual'].mean()
    
    print(f"\nDISTILLED TRANSFORMER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})")
    print(f"L/S Portfolio Spread: {(top - bottom):+.2f} standard deviations")
    
    # Save the highly-intelligent embedding weights!
    encoder_state_dict = {k: v for k, v in model.state_dict().items() if 'regressor' not in k}
    torch.save(encoder_state_dict, "EXP5_FundamentalsEncoder_Distilled.pt")
    print("Teacher-Distilled Encoder weights saved to: EXP5_FundamentalsEncoder_Distilled.pt")
    
    return model

distilled_enc = train_distillation_encoder(epochs=20) # Train a bit longer for distillation

# CELL
# CELL: The Novel VIB-Transformer for Fundamentals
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
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token*4,
            batch_first=True, norm_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # --- THE VARIATIONAL BOTTLENECK ---
        # Instead of one deterministic projection, we project to a Distribution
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
        
        # Calculate Mean and Log-Variance of the embedding space
        mu = self.mu_proj(cls_out)
        logvar = self.logvar_proj(cls_out)
        
        # During inference (fusion), we just use the deterministic Mean (the pure 768d signal)
        if return_embedding: 
            return mu 
            
        # Reparameterization Trick: z = mu + epsilon * sigma
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        
        pred = self.regressor(z)
        
        # KL Divergence: Mathematically penalizes redundant information
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        
        return pred, kl_loss.mean()

def train_vib_fundamentals(epochs=20, batch_size=64, lr=3e-4, beta=0.01):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training VIB-Transformer on {device}...")
    
    dataset = FundamentalsDataset(fund_dataset_dict)
    train_indices = [i for i, y in enumerate(dataset.years) if y < 2023]
    val_indices = [i for i, y in enumerate(dataset.years) if y == 2023]
    
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)
    
    model = VIB_FundEncoder(num_features=286, num_sectors=15).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    
    # We use Pairwise Ranking Loss here too, because it proved dominant
    rank_loss_fn = nn.MarginRankingLoss(margin=0.1)
    
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            features = batch['features'].to(device)
            prob_mask = batch['mask'].to(device)
            sector_id = torch.clamp(batch['sector'].to(device), min=0)
            target = batch['target'].to(device).unsqueeze(1)
            
            if features.shape[0] < 2: continue
            
            pred, kl_loss = model(features, prob_mask, sector_id)
            
            # Pairwise Ranking Tournament
            pred_i = pred
            pred_j = torch.roll(pred, shifts=1, dims=0)
            target_i = target
            target_j = torch.roll(target, shifts=1, dims=0)
            
            y_sign = torch.sign(target_i - target_j)
            loss_rank = rank_loss_fn(pred_i, pred_j, y_sign)
            
            # Total Loss = Rank Loss + (Beta * KL Divergence Penalty)
            loss = loss_rank + (beta * kl_loss)
            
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
            
            # Note: We just use the 'return_embedding=True' logic to bypass the noise sampler
            mu_embed = model(features, prob_mask, sector_id, return_embedding=True)
            preds = model.regressor(mu_embed).cpu().numpy().flatten()
            
            for j in range(len(targets)):
                results.append({'pred': preds[j], 'actual': targets[j]})
                
    res_df = pd.DataFrame(results)
    ic, p = stats.spearmanr(res_df['pred'], res_df['actual'])
    
    print(f"\nNOVEL VIB-TRANSFORMER | 2023 OOS Rank IC: {ic:+.4f} (p={p:.3f})")
    return model

vib_model = train_vib_fundamentals(epochs=20)

# CELL
# CELL: Save the SOTA VIB-Transformer
import torch
torch.save({k: v for k, v in vib_model.state_dict().items() if 'regressor' not in k}, "EXP5_FundamentalsEncoder_VIB_SOTA.pt")
print("Novel VIB Fundamentals weights successfully saved! (+0.1359 Rank IC)")

# CELL
import os
import duckdb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.preprocessing import QuantileTransformer


import random
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("--- BUILDING THE FLAWLESS VIB FUNDAMENTALS ENCODER ---")

DATA_DIR = "/home/kunal/hardik/ai_training_dataset_clean"
FUND_PATH = os.path.join(DATA_DIR, "3_Fundamentals_Master.parquet")
META_PATH = os.path.join(DATA_DIR, "1_Company_Metadata.parquet")
INDEX_PATH = "/home/kunal/hardik/EXP4/EXP4_Dataset.parquet"

# 1. EXTRACT RAW DATA
print("1. Querying raw data...")
index_df = pd.read_parquet(INDEX_PATH, columns=['symbol', 'year', 'fwd_return_63d'])
index_df['target_z'] = index_df.groupby('year')['fwd_return_63d'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))

con = duckdb.connect()
con.register('index_df', index_df)

# We use the previous feature list and join logic
schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{FUND_PATH}')").fetchdf()
numeric_cols = schema_df[schema_df['column_type'].isin(['DOUBLE', 'FLOAT', 'BIGINT', 'INTEGER'])]['column_name'].tolist()
feature_cols = [c for c in numeric_cols if c.lower() not in ['cik', 'year', 'period']]
feature_str = ",\n        ".join([f'f."{c}"' for c in feature_cols])

query = f"""
    SELECT 
        i.symbol, i.year, i.target_z, m.sector, m.marketCap,
        {feature_str}
    FROM index_df i
    INNER JOIN read_parquet('{FUND_PATH}') f 
        ON i.symbol = f.symbol AND CAST(i.year AS VARCHAR) = SUBSTRING(CAST(f.date AS VARCHAR), 1, 4)
    LEFT JOIN read_parquet('{META_PATH}') m ON i.symbol = m.symbol
"""
raw_fund_df = con.execute(query).fetchdf().drop_duplicates(subset=['symbol', 'year'], keep='last')
raw_fund_df['sector_id'] = raw_fund_df['sector'].fillna("Unknown").astype('category').cat.codes

# 2. FIX FLAW 1: STRICT TEMPORAL SPLIT BEFORE IMPUTATION & SCALING
print("2. Applying honest Train/Test splits and fitting QuantileTransformer...")
train_mask = raw_fund_df['year'] < 2023
test_mask = raw_fund_df['year'] == 2023

# Compute median ONLY on the training set
train_medians = raw_fund_df[train_mask][feature_cols].median()
imputed_train = raw_fund_df[train_mask][feature_cols].fillna(train_medians)
imputed_test = raw_fund_df[test_mask][feature_cols].fillna(train_medians)

# Fit QuantileTransformer ONLY on the training set
scaler = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=42)
X_train_scaled = scaler.fit_transform(imputed_train)
X_test_scaled = scaler.transform(imputed_test) # Transform Test safely!

# Probabilistic Missing Mask (Simplified placeholder for brevity)
mask_train = raw_fund_df[train_mask][feature_cols].isna().astype(np.float32).values
mask_test = raw_fund_df[test_mask][feature_cols].isna().astype(np.float32).values

# 3. CONSTRUCT DATA LOADERS
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
M_train_t = torch.tensor(mask_train, dtype=torch.float32)
S_train_t = torch.tensor(raw_fund_df[train_mask]['sector_id'].values, dtype=torch.long)
Y_train_t = torch.tensor(raw_fund_df[train_mask]['target_z'].values, dtype=torch.float32)

X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
M_test_t = torch.tensor(mask_test, dtype=torch.float32)
S_test_t = torch.tensor(raw_fund_df[test_mask]['sector_id'].values, dtype=torch.long)
Y_test_t = torch.tensor(raw_fund_df[test_mask]['target_z'].values, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_t, M_train_t, S_train_t, Y_train_t), batch_size=128, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_t, M_test_t, S_test_t, Y_test_t), batch_size=256, shuffle=False)

# 4. FIX FLAW 2 & 3: PERFECTED VIB TRANSFORMER & LOSSES
class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, d_token):
        super().__init__()
        self.w = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.b = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.m_w = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
    def forward(self, x, mask):
        return x.unsqueeze(-1) * self.w.unsqueeze(0) + self.b.unsqueeze(0) + mask.unsqueeze(-1) * self.m_w.unsqueeze(0)

class Perfect_VIB_FundEncoder(nn.Module):
    def __init__(self, num_features, num_sectors, d_token=64, d_model=768):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_token)
        self.sec_embed = nn.Embedding(num_sectors, d_token)
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, num_features + 2, d_token) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=4, dim_feedforward=d_token*4, batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        
        self.mu_proj = nn.Linear(d_token, d_model)
        self.logvar_proj = nn.Linear(d_token, d_model)
        self.regressor = nn.Linear(d_model, 1)
        
    def forward(self, features, mask, sector_id, return_embedding=False):
        B = features.shape[0]
        f_tok = self.tokenizer(features, mask)
        s_tok = self.sec_embed(sector_id).unsqueeze(1)
        c_tok = self.cls.expand(B, -1, -1)
        
        out = self.transformer(torch.cat([c_tok, s_tok, f_tok], dim=1) + self.pos)
        cls_out = out[:, 0, :]
        
        mu, logvar = self.mu_proj(cls_out), self.logvar_proj(cls_out)
        if return_embedding: return mu
        
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        pred = self.regressor(z)
        
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return pred, kl_loss.mean()

print("\n3. Training mathematically sound VIB Encoder...")
DEVICE = torch.device('cuda:1')
model = Perfect_VIB_FundEncoder(len(feature_cols), raw_fund_df['sector_id'].max() + 1).to(DEVICE)
opt = AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)

mse_loss_fn = nn.MSELoss()
rank_loss_fn = nn.MarginRankingLoss(margin=0.05)

for ep in range(20):
    model.train()
    for xb, mb, sb, yb in train_loader:
        if xb.shape[0] < 2: continue
        xb, mb, sb, yb = xb.to(DEVICE), mb.to(DEVICE), sb.to(DEVICE), yb.to(DEVICE).unsqueeze(1)
        
        pred, kl_loss = model(xb, mb, sb)
        
        # FLAW 2 FIXED: Include the vital MSE loss to anchor magnitudes!
        loss_mse = mse_loss_fn(pred, yb)
        
        # FLAW 3 FIXED: O(N^2) Efficient Pairwise Ranking!
        # Broadcast subtraction to create all possible pairs in the batch
        pred_diff = pred - pred.T
        target_diff = torch.sign(yb - yb.T)
        
        # We extract the upper triangle indices (all unique i, j pairs where i < j)
        i, j = torch.triu_indices(pred.size(0), pred.size(0), offset=1)
        loss_rank = rank_loss_fn(pred[i].squeeze(), pred[j].squeeze(), target_diff[i, j])
        
        # The true VIB objective
        loss = loss_mse + (2.0 * loss_rank) + (0.01 * kl_loss)
        
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

# 5. HONEST EVALUATION
model.eval()
preds_list, actuals_list = [], []
with torch.no_grad():
    for xb, mb, sb, yb in test_loader:
        mu_embed = model(xb.to(DEVICE), mb.to(DEVICE), sb.to(DEVICE), return_embedding=True)
        preds = model.regressor(mu_embed).cpu().numpy().flatten()
        preds_list.extend(preds)
        actuals_list.extend(yb.numpy())

ic, p = stats.spearmanr(preds_list, actuals_list)
print(f"\nTRUE VIB-TRANSFORMER | 2023 Honest Rank IC: {ic:+.4f} (p={p:.3f})")

torch.save({k: v for k, v in model.state_dict().items() if 'regressor' not in k}, "EXP5_Fun.pt")

# CELL

