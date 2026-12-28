"""
PRISM-X Out-of-Sample Backtest (2023 Val + 2024 Test)
=====================================================
Pure alpha extraction evaluation. No training metrics.

Paste this entire cell into a new cell in training.ipynb and run it.
It loads everything fresh on cuda:1 — no dependency on existing kernel state.
"""

import os, re, json, random, sys
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# Fix import path for clean notebook kernels running from notebooks/
sys.path.insert(0, '/home/kunal/hardik/PRISM_X')
from traversal.agent import TraversalGraph, PRISMAgenticModel
from query_engine import MODALITIES, MOD_PHRASES

# ─── CONFIG ───
DEVICE = "cuda:1"
PRISM_DIR = "/home/kunal/hardik/PRISM_X"
CHECKPOINT = f"{PRISM_DIR}/notebooks/prism_x_grpo_epoch_41.pt"
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

NUM_QUERIES_PER_SPLIT = 200
UNIVERSE_SIZE = 10
N_LONG = 2
N_SHORT = 2
TEMPERATURE = 0.1          # near-greedy for deterministic alpha signal
MAX_NEW_TOKENS = 2048
SEED = 777

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ═══════════════════════════════════════════════════════════════════════
# 1. LOAD MODEL
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("1. LOADING MODEL + GRAPH + CHECKPOINT")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base_llm = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="sdpa"
)
lora_config = LoraConfig(
    r=64, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"
)
policy_llm = get_peft_model(base_llm, lora_config)

concept_tree = torch.load(f"{PRISM_DIR}/concept_tree.pt", map_location='cpu', weights_only=False)
proj_data = torch.load(f"{PRISM_DIR}/projectors.pt", map_location='cpu', weights_only=False)
missing_tokens = {k: v.to(DEVICE) for k, v in proj_data['missing_tokens'].items()}

tree_struct = concept_tree['tree_structure']
inter_to_leaves = {name: [] for name, info in tree_struct.items() if info['level'] == 'intermediate'}
for mod, anchors in proj_data['modality_anchors'].items():
    if mod == 'news':
        for m in range(12):
            anchor = proj_data['month_to_anchor'][m]
            if anchor in inter_to_leaves:
                inter_to_leaves[anchor].append(f"news_{m}")
    else:
        for anchor in anchors:
            if anchor in inter_to_leaves:
                inter_to_leaves[anchor].append(mod)

graph = TraversalGraph(
    tree_struct, concept_tree['concept_embeddings'],
    inter_to_leaves, missing_tokens, device=DEVICE
).to(DEVICE)

agent = PRISMAgenticModel(policy_llm, tokenizer, graph, device=DEVICE)
print(f"  Loading checkpoint: {CHECKPOINT}")
agent.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True), strict=False)
for param in agent.traversal_graph.gate_biases.values():
    param.data.zero_()
agent.eval()
for param in agent.parameters():
    param.requires_grad = False
print("  ✅ Agent loaded and frozen for inference.")

# ═══════════════════════════════════════════════════════════════════════
# 2. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("2. LOADING DATA")
print("=" * 70)

db = torch.load(f"{PRISM_DIR}/PRISM_X_Latent_Universe.pt", map_location='cpu', weights_only=False)
id_mapping = torch.load(f"{PRISM_DIR}/company_id_mapping.pt", weights_only=False)
rewards_db = torch.load(f"{PRISM_DIR}/grpo_reward_metrics.pt", map_location='cpu', weights_only=False)
id_to_symbol = id_mapping['id_to_symbol']
symbol_to_id = id_mapping['symbol_to_id']
key_to_idx = {tuple(k): i for i, k in enumerate(db['keys'])}

split_groups = defaultdict(lambda: defaultdict(list))
for i, s in enumerate(db['splits']):
    if s in ('val', 'test') and not np.isnan(db['targets'][i].item()):
        yr = db['keys'][i][1]
        split_groups[s][yr].append(i)

for s in ('val', 'test'):
    for y, idxs in sorted(split_groups[s].items()):
        print(f"  {s} year {y}: {len(idxs)} companies")

# ═══════════════════════════════════════════════════════════════════════
# 3. BACKTEST LOOP
# ═══════════════════════════════════════════════════════════════════════
SYS_PROMPT = (
    "You are a thoughtful quantitative financial analyst. "
    "You always reason step-by-step within a <think> block about financial metrics, "
    "risk, and momentum before making a final portfolio decision."
)

def run_split(split_name, year_groups):
    print(f"\n{'=' * 70}")
    print(f"BACKTEST: {split_name.upper()}")
    print(f"{'=' * 70}")

    rng = np.random.default_rng(SEED)
    years = sorted(year_groups.keys())
    is_2024 = any(y == 2024 for y in years)
    results, format_failures, total_queries = [], 0, 0

    for q_idx in range(NUM_QUERIES_PER_SPLIT):
        year = int(rng.choice(years))
        pool = year_groups[year]
        if len(pool) < UNIVERSE_SIZE:
            continue

        selected = rng.choice(pool, size=UNIVERSE_SIZE, replace=False).tolist()
        company_data = []
        for db_idx in selected:
            sym = db['keys'][db_idx][0]
            cid = symbol_to_id[sym]
            fwd = db['targets'][db_idx].item()
            company_data.append((db_idx, cid, sym, fwd))
        company_data.sort(key=lambda x: x[3], reverse=True)

        gt_longs = [str(cd[1]) for cd in company_data[:N_LONG]]
        gt_shorts = [str(cd[1]) for cd in company_data[-N_SHORT:]]

        real_cids = [str(cd[1]) for cd in company_data]
        dummy_pool = random.sample(range(100, 1000), len(real_cids))
        dummy_ids = [str(d) for d in dummy_pool]
        dummy_to_real = {dummy_ids[i]: real_cids[i] for i in range(len(real_cids))}

        n_mods = rng.integers(2, 5)
        active_mods = list(rng.choice(MODALITIES, size=n_mods, replace=False))
        phrases = [random.choice(MOD_PHRASES[m]) for m in active_mods]
        mod_text = phrases[0] if len(phrases) == 1 else (
            f"{phrases[0]} and {phrases[1]}" if len(phrases) == 2 else
            ", ".join(phrases[:-1]) + f", and {phrases[-1]}"
        )

        company_str = ", ".join(f"<Company_{d}>" for d in dummy_ids)
        example_ids = dummy_ids[:3]
        query_text = (
            f"Out of {company_str}, I need {N_LONG} longs and {N_SHORT} shorts. "
            f"Use {mod_text} to make the call.\n\n"
            f"Please analyze the query based on your financial expertise. "
            f"Output exactly {N_LONG} longs and {N_SHORT} shorts as company IDs.\n"
            f"First, think step-by-step about the financial metrics, risk profile, and momentum.\n"
            f"Then, provide your final answer.  You must end your response with exactly "
            f"<longs>[comma-separated company IDs]</longs> and "
            f"<shorts>[comma-separated company IDs]</shorts> "
            f"using ONLY the company numbers from the query above "
            f"(e.g. {', '.join(example_ids)})."
        )

        # Build leaves
        leaves_list = []
        for i, (db_idx, cid, sym, fwd) in enumerate(company_data):
            leaves = {}
            for mod in ['fund', 'esg', 'price', 'sec_biz', 'sec_risk', 'sec_mda']:
                leaves[mod] = db['embeddings'][mod][db_idx].to(DEVICE).float() if db['masks'][mod][db_idx].item() else None
            for m in range(12):
                mk = f"news_{m}"
                if is_2024:
                    leaves[mk] = None
                else:
                    leaves[mk] = db['embeddings']['news'][db_idx][m].to(DEVICE).float() if db['masks']['news'][db_idx][m].item() else None
            leaves_list.append(leaves)

        total_queries += 1
        import time
        t0 = time.time()
        print(f"\n⏳ Query {q_idx+1}/{NUM_QUERIES_PER_SPLIT} | {len(leaves_list)} companies | Generating...", end=" ", flush=True)
        try:
            with torch.no_grad():
                response, traces, _ = agent.generate_response(
                    query_text, leaves_list, SYS_PROMPT,
                    max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                    num_return_sequences=1
                )
            print(f"Done in {time.time()-t0:.1f}s | {len(response)} chars", flush=True)
        except Exception as e:
            print(f"ERROR in {time.time()-t0:.1f}s: {e}", flush=True)
            format_failures += 1
            continue

        parsed = PRISMAgenticModel.parse_selection(response)
        pred_l = parsed.get('longs', [])
        pred_s = parsed.get('shorts', [])
        if not pred_l and not pred_s:
            format_failures += 1
            continue

        def resolve(ids):
            out = []
            for d in ids:
                c = re.sub(r'\D', '', d)
                if c in dummy_to_real:
                    out.append(dummy_to_real[c])
            return out

        pred_longs_real = resolve(pred_l)
        pred_shorts_real = resolve(pred_s)

        def get_alphas(cids):
            alphas = []
            for rcid in cids:
                sym = id_to_symbol.get(int(rcid))
                if sym and (sym, year) in rewards_db:
                    alphas.append(rewards_db[(sym, year)]['alpha'])
            return alphas

        long_a = get_alphas(pred_longs_real)
        short_a = get_alphas(pred_shorts_real)
        portfolio_alpha = (np.mean(long_a) if long_a else 0) - (np.mean(short_a) if short_a else 0)

        gt_long_a = get_alphas(gt_longs)
        gt_short_a = get_alphas(gt_shorts)
        optimal_alpha = (np.mean(gt_long_a) if gt_long_a else 0) - (np.mean(gt_short_a) if gt_short_a else 0)

        result_entry = {
            'query_idx': q_idx, 'year': year,
            'portfolio_alpha': portfolio_alpha,
            'optimal_alpha': optimal_alpha,
            'alpha_capture': portfolio_alpha / optimal_alpha if abs(optimal_alpha) > 1e-6 else 0.0,
            'long_overlap': len(set(pred_longs_real) & set(gt_longs)),
            'short_overlap': len(set(pred_shorts_real) & set(gt_shorts)),
        }
        results.append(result_entry)

        # Print EVERY query live
        ra = np.mean([r['portfolio_alpha'] for r in results])
        pr = sum(1 for r in results if r['portfolio_alpha'] > 0) / len(results)
        print(f"\n{'─' * 80}")
        print(f"[{q_idx+1}/{NUM_QUERIES_PER_SPLIT}] Year: {year} | Alpha: {portfolio_alpha:+.4f} | Optimal: {optimal_alpha:+.4f} | Capture: {result_entry['alpha_capture']:.2%}")
        print(f"  Longs: {pred_longs_real} (overlap {result_entry['long_overlap']}/{N_LONG}) | Shorts: {pred_shorts_real} (overlap {result_entry['short_overlap']}/{N_SHORT})")
        print(f"  Running Mean Alpha: {ra:+.4f} | Positive Rate: {pr:.1%} | FP: {format_failures}/{total_queries}")
        print(f"  Query: {query_text[:200]}...")
        print(f"  Response (last 500 chars): ...{response[-500:]}")
        sys.stdout.flush()

        torch.cuda.empty_cache()

    # ─── SUMMARY ───
    if not results:
        print("  No valid results!")
        return results

    alphas = [r['portfolio_alpha'] for r in results]
    captures = [r['alpha_capture'] for r in results if r['alpha_capture'] != 0]
    lo = [r['long_overlap'] for r in results]
    so = [r['short_overlap'] for r in results]

    print(f"\n{'─' * 70}")
    print(f"RESULTS: {split_name.upper()} ({len(results)} valid queries)")
    print(f"{'─' * 70}")
    print(f"  📊 ALPHA GENERATION:")
    print(f"     Mean Portfolio Alpha:    {np.mean(alphas):+.4f}")
    print(f"     Median Portfolio Alpha:  {np.median(alphas):+.4f}")
    print(f"     Std Portfolio Alpha:     {np.std(alphas):.4f}")
    print(f"     Positive Alpha Queries:  {sum(1 for a in alphas if a > 0)}/{len(alphas)} ({sum(1 for a in alphas if a > 0)/len(alphas):.1%})")
    print(f"     Total Cumulative Alpha:  {sum(alphas):+.4f}")
    if captures:
        print(f"     Alpha Capture Ratio:     {np.mean(captures):.2%}")
    print(f"\n  🎯 SELECTION ACCURACY:")
    print(f"     Mean Long Overlap:       {np.mean(lo):.2f} / {N_LONG}")
    print(f"     Mean Short Overlap:      {np.mean(so):.2f} / {N_SHORT}")
    print(f"\n  📋 FORMAT:")
    print(f"     Format Failures:         {format_failures}/{total_queries} ({format_failures/max(total_queries,1):.1%})")

    # Quintile analysis
    sorted_r = sorted(results, key=lambda x: x['portfolio_alpha'])
    q_size = max(1, len(sorted_r) // 5)
    print(f"\n  📈 QUINTILE ANALYSIS:")
    for qi in range(5):
        s, e = qi * q_size, (qi + 1) * q_size if qi < 4 else len(sorted_r)
        qa = [r['portfolio_alpha'] for r in sorted_r[s:e]]
        label = ['Q1 (Worst)', 'Q2', 'Q3', 'Q4', 'Q5 (Best)'][qi]
        print(f"     {label}: Mean Alpha = {np.mean(qa):+.4f} | N = {len(qa)}")

    return results

# ═══════════════════════════════════════════════════════════════════════
# 4. RUN
# ═══════════════════════════════════════════════════════════════════════
val_results = run_split("Validation (2023)", split_groups['val'])
torch.cuda.empty_cache()
test_results = run_split("Test (2024)", split_groups['test'])

# Save
out = {'val': val_results, 'test': test_results}
with open(f"{PRISM_DIR}/scratch/backtest_results.json", 'w') as f:
    json.dump(out, f, indent=2, default=str)

print(f"\n{'=' * 70}")
print("COMBINED OOS SUMMARY")
print(f"{'=' * 70}")
for label, res in [("Val 2023", val_results), ("Test 2024", test_results)]:
    if res:
        a = [r['portfolio_alpha'] for r in res]
        print(f"  {label}: Mean Alpha = {np.mean(a):+.4f} | "
              f"Positive Rate = {sum(1 for x in a if x > 0)/len(a):.1%} | "
              f"Cumulative = {sum(a):+.4f} | N = {len(res)}")
