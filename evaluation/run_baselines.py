"""
PRISM-X Baselines Backtest
==========================
Runs mathematical and quantitative baselines on the exact same query sequences (same SEED and pools)
used in the PRISM-X OOS backtest.

Baselines:
1. Random Selection (Expected Alpha = 0.0)
2. Historical Price Momentum (Long top 2 / Short bottom 2 by historical 252-day return)
3. Trailing Return Momentum (Alternative momentum window)
"""

import os, json, random, sys
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

PRISM_DIR = "/home/kunal/hardik/PRISM_X"
sys.path.insert(0, PRISM_DIR)

SEED = 777
NUM_QUERIES_PER_SPLIT = 200
UNIVERSE_SIZE = 10
N_LONG = 2
N_SHORT = 2

random.seed(SEED)
np.random.seed(SEED)

print("Loading PRISM-X Latent Universe and reward metrics...")
db = torch.load(f"{PRISM_DIR}/PRISM_X_Latent_Universe.pt", map_location='cpu', weights_only=False)
id_mapping = torch.load(f"{PRISM_DIR}/company_id_mapping.pt", weights_only=False)
rewards_db = torch.load(f"{PRISM_DIR}/grpo_reward_metrics.pt", map_location='cpu', weights_only=False)
id_to_symbol = id_mapping['id_to_symbol']
symbol_to_id = id_mapping['symbol_to_id']

# Map keys (symbol, year) to database index for quick lookup
key_to_idx = {tuple(k): i for i, k in enumerate(db['keys'])}

print("Loading raw price history for momentum calculation...")
price_df = pd.read_parquet(f"{PRISM_DIR}/PRISM_Price_Dataset.parquet", columns=['symbol', 'year', 'price_history_252d_flat'])
# Create a mapping of (symbol, year) -> price_history list
price_history_map = {}
for _, row in price_df.iterrows():
    price_history_map[(row['symbol'], int(row['year']))] = row['price_history_252d_flat']

print(f"Loaded {len(price_history_map)} price histories.")

split_groups = defaultdict(lambda: defaultdict(list))
for i, s in enumerate(db['splits']):
    if s in ('val', 'test') and not np.isnan(db['targets'][i].item()):
        yr = db['keys'][i][1]
        split_groups[s][yr].append(i)

def get_alphas(symbols, year):
    alphas = []
    for sym in symbols:
        if (sym, year) in rewards_db:
            alphas.append(rewards_db[(sym, year)]['alpha'])
        else:
            alphas.append(0.0)
    return alphas

def get_historical_momentum(symbol, year):
    key = (symbol, int(year))
    if key not in price_history_map:
        return 0.0
    history = price_history_map[key]
    if len(history) < 1260:
        return 0.0
    # Day 0 Close to Day 251 Close
    close_start = history[3]  # Day 0 Close
    close_end = history[251 * 5 + 3]  # Day 251 Close
    if close_start <= 1e-5:
        return 0.0
    return (close_end / close_start) - 1.0

def run_baselines(split_name, year_groups):
    rng = np.random.default_rng(SEED)
    years = sorted(year_groups.keys())
    
    random_alphas = []
    momentum_alphas = []
    optimal_alphas = []
    
    for q_idx in range(NUM_QUERIES_PER_SPLIT):
        year = int(rng.choice(years))
        pool = year_groups[year]
        if len(pool) < UNIVERSE_SIZE:
            continue

        selected_indices = rng.choice(pool, size=UNIVERSE_SIZE, replace=False).tolist()
        company_data = []
        for idx in selected_indices:
            sym = db['keys'][idx][0]
            fwd = db['targets'][idx].item()
            mom = get_historical_momentum(sym, year)
            company_data.append((sym, fwd, mom))
            
        # 1. OPTIMAL (Oracle)
        # Sort by forward return descending
        company_data.sort(key=lambda x: x[1], reverse=True)
        opt_longs = [x[0] for x in company_data[:N_LONG]]
        opt_shorts = [x[0] for x in company_data[-N_SHORT:]]
        opt_alpha = np.mean(get_alphas(opt_longs, year)) - np.mean(get_alphas(opt_shorts, year))
        optimal_alphas.append(opt_alpha)

        # 2. RANDOM SELECTION (Average over 100 trials for stability)
        q_rand_alphas = []
        for _ in range(100):
            shuffled = list(company_data)
            random.shuffle(shuffled)
            rand_longs = [x[0] for x in shuffled[:N_LONG]]
            rand_shorts = [x[0] for x in shuffled[-N_SHORT:]]
            rand_alpha = np.mean(get_alphas(rand_longs, year)) - np.mean(get_alphas(rand_shorts, year))
            q_rand_alphas.append(rand_alpha)
        random_alphas.append(np.mean(q_rand_alphas))

        # 3. HISTORICAL PRICE MOMENTUM
        # Sort by historical momentum descending
        company_data.sort(key=lambda x: x[2], reverse=True)
        mom_longs = [x[0] for x in company_data[:N_LONG]]
        mom_shorts = [x[0] for x in company_data[-N_SHORT:]]
        mom_alpha = np.mean(get_alphas(mom_longs, year)) - np.mean(get_alphas(mom_shorts, year))
        momentum_alphas.append(mom_alpha)

    # Compile split results
    metrics = {
        'random': {
            'mean_alpha': float(np.mean(random_alphas)),
            'std_alpha': float(np.std(random_alphas)),
            'cumulative_alpha': float(np.sum(random_alphas)),
            'positive_rate': float(sum(1 for a in random_alphas if a > 0) / len(random_alphas)),
            'sharpe': float(np.mean(random_alphas) / (np.std(random_alphas) + 1e-8) * np.sqrt(252)) # standard annualized
        },
        'momentum': {
            'mean_alpha': float(np.mean(momentum_alphas)),
            'std_alpha': float(np.std(momentum_alphas)),
            'cumulative_alpha': float(np.sum(momentum_alphas)),
            'positive_rate': float(sum(1 for a in momentum_alphas if a > 0) / len(momentum_alphas)),
            'sharpe': float(np.mean(momentum_alphas) / (np.std(momentum_alphas) + 1e-8) * np.sqrt(252))
        },
        'optimal': {
            'mean_alpha': float(np.mean(optimal_alphas)),
            'std_alpha': float(np.std(optimal_alphas)),
            'cumulative_alpha': float(np.sum(optimal_alphas)),
            'positive_rate': float(sum(1 for a in optimal_alphas if a > 0) / len(optimal_alphas)),
            'sharpe': float(np.mean(optimal_alphas) / (np.std(optimal_alphas) + 1e-8) * np.sqrt(252))
        }
    }
    
    print(f"\nResults for {split_name}:")
    print(f"  Random:    Mean Alpha = {metrics['random']['mean_alpha']:+.4f} | Sharpe = {metrics['random']['sharpe']:.2f}")
    print(f"  Momentum:  Mean Alpha = {metrics['momentum']['mean_alpha']:+.4f} | Sharpe = {metrics['momentum']['sharpe']:.2f}")
    print(f"  Optimal:   Mean Alpha = {metrics['optimal']['mean_alpha']:+.4f} | Sharpe = {metrics['optimal']['sharpe']:.2f}")
    
    return metrics

print("Running Baselines for Val 2023...")
val_baselines = run_baselines("Val 2023", split_groups['val'])

print("Running Baselines for Test 2024...")
test_baselines = run_baselines("Test 2024", split_groups['test'])

baseline_results = {
    'val_2023': val_baselines,
    'test_2024': test_baselines
}

with open(f"{PRISM_DIR}/scratch/baseline_results.json", 'w') as f:
    json.dump(baseline_results, f, indent=2)
print("Saved baseline results to scratch/baseline_results.json")
