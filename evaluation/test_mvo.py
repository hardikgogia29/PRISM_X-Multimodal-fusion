import os, json, random, sys
import numpy as np
import pandas as pd
import torch
import scipy.stats as stats
from scipy.optimize import minimize
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

PRISM_DIR = "/home/kunal/hardik/PRISM_X"
sys.path.insert(0, PRISM_DIR)

SEED = 777
NUM_QUERIES = 50 # Just test 50 to be fast
UNIVERSE_SIZE = 10
N_LONG = 2

random.seed(SEED)
np.random.seed(SEED)

db = torch.load(f"{PRISM_DIR}/PRISM_X_Latent_Universe.pt", map_location='cpu', weights_only=False)
rewards_db = torch.load(f"{PRISM_DIR}/grpo_reward_metrics.pt", map_location='cpu', weights_only=False)

price_df = pd.read_parquet(f"{PRISM_DIR}/PRISM_Price_Dataset.parquet", columns=['symbol', 'year', 'price_history_252d_flat'])
price_history_map = {(row['symbol'], int(row['year'])): row['price_history_252d_flat'] for _, row in price_df.iterrows()}

split_groups = defaultdict(lambda: defaultdict(list))
for i, s in enumerate(db['splits']):
    if s == 'val' and not np.isnan(db['targets'][i].item()):
        split_groups[s][db['keys'][i][1]].append(i)

def get_alphas(symbols, year):
    return [rewards_db.get((sym, year), {}).get('alpha', 0.0) for sym in symbols]

def get_returns_matrix(symbols, year):
    # returns a matrix of shape (251, len(symbols)) of daily returns
    ret_matrix = []
    for sym in symbols:
        key = (sym, int(year))
        if key not in price_history_map or len(price_history_map[key]) < 1260:
            ret_matrix.append(np.zeros(251))
            continue
        closes = [price_history_map[key][d * 5 + 3] for d in range(252)]
        if closes[0] <= 1e-5:
            ret_matrix.append(np.zeros(251))
            continue
        daily_rets = [(closes[i]/closes[i-1]) - 1.0 for i in range(1, 252)]
        ret_matrix.append(daily_rets)
    return np.array(ret_matrix).T

def optimize_mvo(expected_returns, cov_matrix):
    # Maximize Sharpe (minimize negative sharpe)
    n = len(expected_returns)
    init_guess = np.ones(n) / n
    bounds = tuple((0.0, 1.0) for _ in range(n)) # Long only for the selected longs
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    def neg_sharpe(w):
        port_ret = np.dot(w, expected_returns)
        port_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
        if port_vol == 0: return 0
        return -(port_ret / port_vol)
        
    res = minimize(neg_sharpe, init_guess, bounds=bounds, constraints=constraints, method='SLSQP')
    return res.x if res.success else init_guess

def optimize_minvol(cov_matrix):
    n = cov_matrix.shape[0]
    init_guess = np.ones(n) / n
    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    def port_var(w):
        return np.dot(w.T, np.dot(cov_matrix, w))
        
    res = minimize(port_var, init_guess, bounds=bounds, constraints=constraints, method='SLSQP')
    return res.x if res.success else init_guess

def run_portfolio_construction(year_groups):
    rng = np.random.default_rng(SEED)
    years = sorted(year_groups.keys())
    
    res_1N = []
    res_MVO = []
    res_MinVol = []
    res_InvVol = []
    
    for q_idx in range(NUM_QUERIES):
        year = int(rng.choice(years))
        pool = year_groups[year]
        if len(pool) < UNIVERSE_SIZE: continue

        company_data = []
        for idx in rng.choice(pool, size=UNIVERSE_SIZE, replace=False):
            sym, fwd = db['keys'][idx][0], db['targets'][idx].item()
            company_data.append({'sym': sym, 'fwd': fwd})
            
        # Sort by forward return (Oracle signal)
        company_data.sort(key=lambda x: x['fwd'], reverse=True)
        longs = [x['sym'] for x in company_data[:N_LONG]]
        
        long_alphas = get_alphas(longs, year)
        long_rets_matrix = get_returns_matrix(longs, year) # shape: (251, 2)
        
        # Expected returns (we can use historical mean, or use the oracle fwd as signal)
        # For realistic MVO baseline, quants use historical mean
        exp_rets = np.mean(long_rets_matrix, axis=0) * 252 
        
        # Covariance matrix (using Ledoit-Wolf shrinkage conceptually, but sample cov for simplicity here)
        cov_matrix = np.cov(long_rets_matrix.T) * 252
        
        # Ensure non-singular / handle edge cases
        if cov_matrix.shape != (N_LONG, N_LONG):
            cov_matrix = np.eye(N_LONG) * 0.04
            
        # 1. 1/N Equal Weight
        w_1N = np.ones(N_LONG) / N_LONG
        
        # 2. MVO (Max Sharpe)
        w_MVO = optimize_mvo(exp_rets, cov_matrix)
        
        # 3. Minimum Variance
        w_MinVol = optimize_minvol(cov_matrix)
        
        # 4. Inverse Volatility (Risk Parity lite)
        vols = np.sqrt(np.diag(cov_matrix))
        w_InvVol = (1.0 / (vols + 1e-8))
        w_InvVol /= np.sum(w_InvVol)
        
        # Evaluate out-of-sample Alpha
        res_1N.append(np.dot(w_1N, long_alphas))
        res_MVO.append(np.dot(w_MVO, long_alphas))
        res_MinVol.append(np.dot(w_MinVol, long_alphas))
        res_InvVol.append(np.dot(w_InvVol, long_alphas))

    print("Portfolio Construction Baselines (Oracle Signal):")
    for name, rets in zip(['1/N (Equal Weight)', 'MVO (Max Sharpe)', 'Minimum Variance', 'Inverse Volatility'], 
                          [res_1N, res_MVO, res_MinVol, res_InvVol]):
        mean_r = np.mean(rets)
        sharpe = (mean_r / (np.std(rets)+1e-8)) * np.sqrt(252)
        print(f"  {name:20s} | Mean Alpha: {mean_r:+.4f} | Sharpe: {sharpe:5.2f}")

run_portfolio_construction(split_groups['val'])
