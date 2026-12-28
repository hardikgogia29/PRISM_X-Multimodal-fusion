"""
PRISM-X Phase 4: Industry-Grade Query Synthesis Engine
Generates realistic financial analyst queries for SFT + GRPO training.
"""

import random
import numpy as np
import torch
import pandas as pd
import json, os, time
from collections import defaultdict, Counter

# ─── MODALITY DEFINITIONS ───

MODALITIES = ['Fundamentals', 'Price Momentum', 'ESG Risk', 'SEC Filings', 'News Narratives']

MOD_PHRASES = {
    'Fundamentals': [
        'balance sheet strength', 'earnings quality', 'core fundamentals',
        'financial health', 'accounting metrics', 'profitability signals',
        'cash flow generation', 'margin trajectory', 'return on capital',
        'working capital efficiency', 'leverage ratios', 'free cash flow yield',
    ],
    'Price Momentum': [
        'recent price action', 'short-term momentum', 'technical trends',
        'price momentum', 'trailing return dynamics', 'price trajectory',
        'relative strength', 'mean reversion signals', 'trend persistence',
        'volume-weighted momentum', 'cross-sectional momentum rank',
    ],
    'ESG Risk': [
        'ESG controversies', 'sustainability risks', 'governance issues',
        'ESG exposure', 'environmental risk profile', 'social responsibility',
        'governance quality', 'ESG trajectory', 'carbon transition risk',
        'board independence', 'stakeholder management',
    ],
    'SEC Filings': [
        '10-K risk disclosures', 'MD&A forward outlook', 'regulatory filings',
        'SEC filing analysis', 'annual report signals', 'disclosed risk factors',
        'management commentary', 'litigation exposure', 'off-balance-sheet items',
        'related party transactions', 'auditor opinion signals',
    ],
    'News Narratives': [
        'recent news sentiment', 'media narrative', 'emerging headlines',
        'news cycle dynamics', 'press coverage trajectory', 'market chatter',
        'analyst commentary', 'headline risk', 'information flow',
        'narrative momentum', 'event-driven signals',
    ],
}

# ─── INDUSTRY-GRADE TEMPLATE BANKS ───

SINGLE_STOCK_TEMPLATES = [
    # PM style
    "I'm looking at <COMPANIES>. Pull up everything on {mods} and tell me — is this a buy or a sell over the next quarter?",
    "Quick take on <COMPANIES>. I need a directional call based on {mods}. Where is this heading?",
    "My desk is debating <COMPANIES>. What does {mods} say about the forward outlook? Give me a conviction call.",
    "I'm sizing a position in <COMPANIES>. Walk me through {mods} and give me a directional view for the next 63 trading days.",
    # Analyst style
    "Initiate coverage on <COMPANIES>. Based on {mods}, what's the recommendation — overweight or underweight?",
    "Run a deep fundamental screen on <COMPANIES>. Focusing specifically on {mods}, is this name showing strength or weakness?",
    "I need a research note on <COMPANIES>. Analyze {mods} and provide a directional forecast.",
    "Evaluate <COMPANIES> through the lens of {mods}. Should we be adding or trimming here?",
    # Risk officer style
    "Flag any concerns on <COMPANIES>. Check {mods} and tell me if this is a name we should be worried about.",
    "We have exposure to <COMPANIES>. Stress-test it against {mods}. Is this a hold or do we need to reduce?",
    # Quant style
    "Score <COMPANIES> on {mods}. Give me a long or short signal based on the factor exposure.",
    "Run <COMPANIES> through the {mods} pipeline. What's the alpha signal saying — positive or negative expected return?",
    # CIO style
    "Brief me on <COMPANIES>. I want a concise assessment using {mods}. Should this be in the book?",
    "Is <COMPANIES> still a conviction name? Reassess using {mods} and give me an updated view.",
    # Casual but professional
    "What's the story with <COMPANIES>? I've been hearing things. Check {mods} and let me know if the thesis still holds.",
    "Somebody pitched <COMPANIES> to me. Run {mods} and tell me if there's actually anything there.",
]

PAIRWISE_TEMPLATES = [
    "Compare <COMPANIES>. Based on {mods}, which one would you go long and which would you short?",
    "Head-to-head: <COMPANIES>. Using {mods}, which is the stronger name right now?",
    "I can only take one of these two positions — <COMPANIES>. Evaluate {mods} and pick a winner.",
    "If you had to allocate to one and fade the other — <COMPANIES> — what does {mods} tell you?",
    "We need to choose between <COMPANIES> for a concentrated position. Analyze {mods} and recommend.",
    "Relative value trade: <COMPANIES>. Using {mods}, which side are you on?",
    "My PM wants a pair trade between <COMPANIES>. Screen {mods} and tell me the long leg and short leg.",
    "Quick comparison — <COMPANIES>. Which has the better risk-adjusted profile based on {mods}?",
    "I'm looking at a switch trade: <COMPANIES>. Does {mods} support rotating from one to the other?",
    "Evaluate <COMPANIES> side by side on {mods}. Give me the stronger conviction name.",
]

LONG_SHORT_TEMPLATES_SMALL = [  # universe 5-10
    "Out of <COMPANIES>, I need {n_long} longs and {n_short} shorts. Use {mods} to make the call.",
    "Here's a small basket: <COMPANIES>. Screen on {mods} and give me your top {n_long} and bottom {n_short}.",
    "I'm running a concentrated book. From <COMPANIES>, pick the best {n_long} to own and worst {n_short} to short based on {mods}.",
    "Evaluate this group — <COMPANIES>. Rank them by {mods} and separate the winners from the losers. I want {n_long} longs, {n_short} shorts.",
    "My universe is <COMPANIES>. Using {mods}, which {n_long} names do you like most and which {n_short} do you like least?",
    "Small portfolio construction: <COMPANIES>. Factor in {mods} and build me a {n_long}/{n_short} long-short book.",
    "We have a sector basket — <COMPANIES>. Analyze {mods} and give me the {n_long} strongest conviction longs and {n_short} shorts.",
    "I need to trim this basket down. From <COMPANIES>, using {mods}, keep the top {n_long} and short the bottom {n_short}.",
    "Quick screen: <COMPANIES>. Based on {mods}, what's your best {n_long} long ideas and worst {n_short} short ideas?",
    "Run <COMPANIES> through your {mods} framework. Give me a clean {n_long}L/{n_short}S portfolio.",
]

LONG_SHORT_TEMPLATES_LARGE = [  # universe 20-50
    "I've got a {u_size}-name universe: <COMPANIES>. Build me a market-neutral book — {n_long} longs, {n_short} shorts — using {mods}.",
    "Screen this {u_size}-stock basket on {mods}. I need the top {n_long} and bottom {n_short}. <COMPANIES>",
    "Here's my coverage universe of {u_size} names: <COMPANIES>. Rank them by {mods} and give me a {n_long}/{n_short} long-short construction.",
    "Portfolio optimization: {u_size} candidates — <COMPANIES>. Using {mods} as your signal, extract the best {n_long} longs and {n_short} shorts.",
    "I'm rebalancing a {u_size}-stock portfolio. Evaluate <COMPANIES> on {mods}. Which {n_long} stay long and which {n_short} flip to short?",
    "Run a cross-sectional sort on these {u_size} names using {mods}: <COMPANIES>. Top {n_long} quintile goes long, bottom {n_short} goes short.",
    "Factor-based selection from {u_size} candidates: <COMPANIES>. Weight the analysis toward {mods}. I want {n_long} longs and {n_short} shorts.",
    "My quant team flagged these {u_size} names: <COMPANIES>. Verify with {mods} and build a {n_long}L/{n_short}S book.",
    "Broad universe screen — {u_size} names: <COMPANIES>. Apply {mods} and construct a market-neutral portfolio. {n_long} longs, {n_short} shorts.",
    "We're launching a new strategy on this {u_size}-stock universe. Rank <COMPANIES> by {mods}. Best {n_long} are longs, worst {n_short} are shorts.",
]

RISK_SCREENING_TEMPLATES = [
    "Run a risk screen on <COMPANIES>. Using {mods}, flag the {n_flag} most vulnerable names.",
    "I need a risk assessment on this basket: <COMPANIES>. Focus on {mods} and identify the {n_flag} highest-risk positions.",
    "We're doing a portfolio stress test. Evaluate <COMPANIES> against {mods} and flag the {n_flag} names with the worst risk profile.",
    "Compliance wants a risk report on <COMPANIES>. Check {mods} and tell me which {n_flag} have the most red flags.",
    "Which of these are ticking time bombs? <COMPANIES>. Screen {mods} and give me the {n_flag} names I should be most worried about.",
    "Risk review: <COMPANIES>. Based on {mods}, which {n_flag} positions have the highest probability of blowing up?",
    "I'm hedging tail risk. From <COMPANIES>, which {n_flag} names have the most concerning {mods} signals?",
    "Our risk committee needs a watch list. Evaluate <COMPANIES> on {mods} and nominate {n_flag} for the alert list.",
    "Pre-earnings risk screen: <COMPANIES>. Using {mods}, which {n_flag} names are most likely to disappoint?",
    "Downside protection analysis — from <COMPANIES>, identify the {n_flag} weakest links based on {mods}.",
]


class QuerySynthesisEngine:
    """Industry-grade query synthesis for PRISM-X SFT + GRPO training."""

    def __init__(self, db, symbol_to_id, year_groups, key_to_dbidx, seed=42):
        self.db = db
        self.sym2id = symbol_to_id
        self.year_groups = year_groups
        self.key2idx = key_to_dbidx
        self.rng = np.random.default_rng(seed)

    def _humanize_mods(self, mods):
        phrases = [random.choice(MOD_PHRASES[m]) for m in mods]
        if len(phrases) == 1:
            return phrases[0]
        if len(phrases) == 2:
            return f"{phrases[0]} and {phrases[1]}"
        return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"

    def _sample_companies(self, year, n, require_targets=True):
        pool = self.year_groups.get(year, [])
        if require_targets:
            pool = [i for i in pool if not np.isnan(self.db['targets'][i].item())]
        if len(pool) < n:
            return None
        return self.rng.choice(pool, size=n, replace=False).tolist()

    def _get_company_id(self, db_idx):
        sym, yr = self.db['keys'][db_idx]
        return self.sym2id[sym]

    def _format_companies(self, cids):
        return ", ".join(f"<Company_{c}>" for c in cids)

    def _sample_reward_weights(self, archetype='balanced'):
        biases = {
            'alpha_heavy':  [4.0, 0.5, 1.5, 1.0],
            'esg_heavy':    [1.0, 4.0, 1.0, 0.5],
            'risk_averse':  [1.5, 0.5, 3.0, 3.0],
            'balanced':     [2.0, 1.5, 2.0, 1.5],
            'momentum':     [5.0, 0.2, 2.0, 0.5],
        }
        w = self.rng.dirichlet(biases.get(archetype, biases['balanced']))
        return {'alpha': float(w[0]), 'esg': float(w[1]), 'sharpe': float(w[2]), 'drawdown': float(w[3])}

    def _fill_template(self, template, cids, mods, **kwargs):
        company_str = self._format_companies(cids)
        mod_text = self._humanize_mods(mods)
        result = template.replace("<COMPANIES>", company_str).replace("{mods}", mod_text)
        for k, v in kwargs.items():
            result = result.replace("{" + k + "}", str(v))
        return result

    # ─── TASK GENERATORS ───

    def gen_single_stock(self, year):
        db_indices = self._sample_companies(year, 1)
        if db_indices is None:
            return None

        n_mods = self.rng.integers(1, 6)
        active_mods = list(self.rng.choice(MODALITIES, size=n_mods, replace=False))
        cid = self._get_company_id(db_indices[0])
        fwd = self.db['targets'][db_indices[0]].item()
        gt_label = "BUY" if fwd > 0 else "SELL"

        template = random.choice(SINGLE_STOCK_TEMPLATES)
        query = self._fill_template(template, [cid], active_mods)

        return {
            'query': query,
            'db_indices': db_indices,
            'company_ids': [cid],
            'year': int(year),
            'universe_size': 1,
            'active_modalities': active_mods,
            'task_type': 'directional_prediction',
            'task_params': {},
            'reward_weights': self._sample_reward_weights('alpha_heavy'),
            'ground_truth_ranking': [(cid, fwd)],
            'ground_truth_answer': f"<selection>{gt_label}</selection>",
            'constraint': 'Output exactly one of: BUY or SELL.',
        }

    def gen_pairwise(self, year):
        db_indices = self._sample_companies(year, 2)
        if db_indices is None:
            return None

        n_mods = self.rng.integers(1, 4)
        active_mods = list(self.rng.choice(MODALITIES, size=n_mods, replace=False))
        cids = [self._get_company_id(i) for i in db_indices]
        r0 = self.db['targets'][db_indices[0]].item()
        r1 = self.db['targets'][db_indices[1]].item()
        winner = cids[0] if r0 > r1 else cids[1]

        template = random.choice(PAIRWISE_TEMPLATES)
        query = self._fill_template(template, cids, active_mods)

        return {
            'query': query,
            'db_indices': db_indices,
            'company_ids': cids,
            'year': int(year),
            'universe_size': 2,
            'active_modalities': active_mods,
            'task_type': 'pairwise_comparison',
            'task_params': {},
            'reward_weights': self._sample_reward_weights('alpha_heavy'),
            'ground_truth_ranking': [(cids[0], r0), (cids[1], r1)],
            'ground_truth_answer': f"<selection>[{winner}]</selection>",
            'constraint': 'Output exactly 1 company ID.',
        }

    def gen_long_short(self, year, universe_size):
        db_indices = self._sample_companies(year, universe_size)
        if db_indices is None:
            return None

        n_mods = self.rng.integers(1, 6)
        active_mods = list(self.rng.choice(MODALITIES, size=n_mods, replace=False))

        select_map = {5: 1, 10: 2, 20: 5, 35: 10, 50: 15}
        n_select = select_map.get(universe_size, max(1, universe_size // 5))

        cids = [self._get_company_id(i) for i in db_indices]

        if universe_size <= 10:
            template = random.choice(LONG_SHORT_TEMPLATES_SMALL)
        else:
            template = random.choice(LONG_SHORT_TEMPLATES_LARGE)

        query = self._fill_template(template, cids, active_mods,
                                     n_long=n_select, n_short=n_select, u_size=universe_size)

        returns = [(cids[i], self.db['targets'][db_indices[i]].item()) for i in range(universe_size)]
        returns.sort(key=lambda x: x[1], reverse=True)
        gt_longs = [cid for cid, _ in returns[:n_select]]
        gt_shorts = [cid for cid, _ in returns[-n_select:]]

        archetype = self.rng.choice(['alpha_heavy', 'balanced', 'risk_averse', 'momentum'])

        return {
            'query': query,
            'db_indices': db_indices,
            'company_ids': cids,
            'year': int(year),
            'universe_size': universe_size,
            'active_modalities': active_mods,
            'task_type': 'long_short',
            'task_params': {'n_long': int(n_select), 'n_short': int(n_select)},
            'reward_weights': self._sample_reward_weights(archetype),
            'ground_truth_ranking': returns,
            'ground_truth_answer': f"<longs>[{', '.join(str(c) for c in gt_longs)}]</longs>\n<shorts>[{', '.join(str(c) for c in gt_shorts)}]</shorts>",
            'constraint': f'Output exactly {n_select} longs and {n_select} shorts as company IDs.',
        }

    def gen_risk_screening(self, year, universe_size):
        db_indices = self._sample_companies(year, universe_size)
        if db_indices is None:
            return None

        risk_mods = ['SEC Filings', 'ESG Risk']
        n_extra = self.rng.integers(0, 3)
        extra = list(self.rng.choice([m for m in MODALITIES if m not in risk_mods],
                                      size=n_extra, replace=False))
        active_mods = risk_mods + extra

        n_flag = max(1, universe_size // 5)
        cids = [self._get_company_id(i) for i in db_indices]

        template = random.choice(RISK_SCREENING_TEMPLATES)
        query = self._fill_template(template, cids, active_mods, n_flag=n_flag)

        returns = [(cids[i], self.db['targets'][db_indices[i]].item()) for i in range(universe_size)]
        returns.sort(key=lambda x: x[1])
        gt_flagged = [cid for cid, _ in returns[:n_flag]]

        return {
            'query': query,
            'db_indices': db_indices,
            'company_ids': cids,
            'year': int(year),
            'universe_size': universe_size,
            'active_modalities': active_mods,
            'task_type': 'risk_screening',
            'task_params': {'n_flag': int(n_flag)},
            'reward_weights': self._sample_reward_weights('risk_averse'),
            'ground_truth_ranking': returns,
            'ground_truth_answer': f"<flagged>[{', '.join(str(c) for c in gt_flagged)}]</flagged>",
            'constraint': f'Output exactly {n_flag} high-risk company IDs.',
        }

    # ─── MAIN GENERATOR ───

    def generate_dataset(self, n_primary=40000, n_secondary=3000,
                         primary_years=None, secondary_years=None):
        if primary_years is None:
            primary_years = [2020, 2021, 2022]
        if secondary_years is None:
            secondary_years = [2019]

        dataset = []
        universe_options = [1, 2, 5, 10, 20, 35, 50]
        task_weights = [0.15, 0.10, 0.20, 0.20, 0.15, 0.10, 0.10]

        def gen_sample(year, u_size):
            if u_size == 1:
                return self.gen_single_stock(year)
            elif u_size == 2:
                return self.gen_pairwise(year)
            elif self.rng.random() < 0.25:
                return self.gen_risk_screening(year, u_size)
            else:
                return self.gen_long_short(year, u_size)

        for label, n_target, years in [
            ("primary", n_primary, primary_years),
            ("secondary", n_secondary, secondary_years),
        ]:
            print(f"Generating {n_target} {label} samples (years {years})...")
            attempts, generated = 0, 0
            u_opts = universe_options if label == "primary" else [1, 2, 5, 10]
            w_opts = task_weights if label == "primary" else [0.25, 0.25, 0.25, 0.25]

            while generated < n_target and attempts < n_target * 5:
                year = self.rng.choice(years)
                u_size = self.rng.choice(u_opts, p=w_opts)
                sample = gen_sample(year, u_size)
                if sample is not None:
                    sample['split'] = label
                    dataset.append(sample)
                    generated += 1
                attempts += 1
                if generated % 10000 == 0 and generated > 0:
                    print(f"  {generated}/{n_target}...")

            print(f"  → {generated} {label} samples generated")

        print(f"\nTotal: {len(dataset)} samples")
        return dataset
