import os
import re
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from traversal.agent import TraversalGraph, PRISMAgenticModel

# Set deterministic random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

DEVICE = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
PRISM_DIR = "/home/kunal/hardik/PRISM_X"

# ==============================================================================
# 1. REWARD ENGINE
# ==============================================================================
def compute_rewards(responses, sample, rewards_db, id_to_symbol, valid_cids, dummy_to_real):
    """
    R_total = Format_Penalty (-3.0) if missing tags, otherwise:
    R_total = (w_a * Alpha) + (w_s * Sharpe) + (w_d * Drawdown) + (w_e * ESG) - Constraint
    """
    rewards = []
    
    weights = sample['reward_weights']
    w_a, w_s, w_d, w_e = weights['alpha'], weights['sharpe'], weights['drawdown'], weights['esg']
    FORMAT_PENALTY = -15.0  # Moderate penalty to preserve GRPO advantage variance
    
    task = sample['task_type']
    params = sample['task_params']
    gt_ans = sample['ground_truth_answer']
    year = int(sample['year'])
    
    for response in responses:
        # Check for mode collapse: ensure sufficient reasoning before </think> or output tags
        think_match = re.search(r'<think>(.*?)(?:</think>|<selection>|<longs>|<shorts>|<flagged>|WINNER)', response, re.DOTALL | re.IGNORECASE)
        reasoning_text = think_match.group(1).strip() if think_match else ""
        
        # Graduated reasoning depth penalty (soft ramp, not hard cutoff)
        # CRITICAL: Never `continue` here — always evaluate the selection below.
        MIN_REASON_LEN = 200  # approx 50 tokens
        if len(reasoning_text) == 0:
            depth_penalty = -10.0  # Penalty for no reasoning
            # Keep a tiny multiplier (0.05) instead of 0.0 so that correct/wrong guesses 
            # still produce different rewards, preventing exactly 0 variance in the batch!
            reward_multiplier = 0.05
        elif len(reasoning_text) < MIN_REASON_LEN:
            # Soft penalty: scales from -10.0 (0 chars) to 0.0 (200 chars)
            depth_penalty = -10.0 * (1.0 - len(reasoning_text) / MIN_REASON_LEN)
            reward_multiplier = max(0.05, len(reasoning_text) / MIN_REASON_LEN)
        else:
            depth_penalty = 0.0
            reward_multiplier = 1.0


        # Penalize repetition of formatting tags
        # rep_count = response.count('</selection>') + response.count('</longs>') + response.count('</flagged>')
        # if rep_count > 1:
        #     depth_penalty -= 3.0 * (rep_count - 1)
                
        parsed = PRISMAgenticModel.parse_selection(response)
        
        if task == 'directional_prediction':
            sel = parsed['selection']
            if len(sel) == 0:
                rewards.append(FORMAT_PENALTY)
                continue
                
            gt_match = re.search(r'<selection>(.*?)</selection>', gt_ans, re.IGNORECASE)
            gt_val = gt_match.group(1).strip().upper() if gt_match else ""
            
            if sel[-1].upper() == gt_val:
                r_dir = 0.5  # Removed positive reward
            else:
                r_dir = -1.0  # Do not scale down negative rewards to prevent hacking
            rewards.append(r_dir + depth_penalty)
            continue
            
        elif task == 'pairwise_comparison':
            sel = parsed['selection']
            if len(sel) != 1:
                rewards.append(FORMAT_PENALTY)
                continue
            picks = {'long': sel}
            expected_total = 1
            
        elif task == 'long_short':
            longs, shorts = parsed['longs'], parsed['shorts']
            if len(longs) == 0 and len(shorts) == 0:
                rewards.append(FORMAT_PENALTY)
                continue
            picks = {'long': longs, 'short': shorts}
            expected_total = params['n_long'] + params['n_short']
            
        elif task == 'risk_screening':
            flagged = parsed['flagged']
            if len(flagged) == 0:
                rewards.append(FORMAT_PENALTY)
                continue
            picks = {'short': flagged}  # Treat as shorts to reward finding bad metrics
            expected_total = params['n_flag']
            
        # 2. Financial Metrics
        r_alpha, r_sharpe, r_drawdown, r_esg = 0.0, 0.0, 0.0, 0.0
        valid_count = 0
        unique_ids = set()
        
        hallucination_penalty = 0.0
        
        for polarity, ids in picks.items():
            mult = 1.0 if polarity == 'long' else -1.0
            for cid in ids:
                try:
                    # Strip out any non-digits (e.g., 'ID3852' -> '3852')
                    clean_cid = re.sub(r'\D', '', cid)
                    if not clean_cid: continue
                    
                    # Prevent RL Reward Hacking: Picking the same company multiple times
                    if clean_cid in unique_ids:
                        continue
                    unique_ids.add(clean_cid)
                    if not clean_cid: continue
                    
                    # Prevent rewards for hallucinated IDs outside the query universe
                    if clean_cid not in valid_cids:
                        hallucination_penalty -= 2.0
                        continue
                        
                    real_cid = dummy_to_real[clean_cid]
                    
                    sym = id_to_symbol[int(real_cid)]
                    if (sym, year) in rewards_db:
                        m = rewards_db[(sym, year)]
                        r_alpha += mult * m['alpha']
                        r_sharpe += mult * m['sharpe']
                        # m['drawdown'] is stored as a negative float (e.g., -0.15 for 15% drawdown).
                        # For longs (mult=1.0): adding m['drawdown'] penalizes large drawdowns (makes reward more negative).
                        # For shorts (mult=-1.0): subtracting m['drawdown'] rewards large drawdowns (makes reward more positive).
                        r_drawdown += mult * m['drawdown']
                        r_esg += mult * m['esg']
                        valid_count += 1
                except Exception:
                    pass
            
        # Language / Mojibake Guardrail (Strict English. Blocks Chinese, German, French)
        # c.isalpha() ensures we still ignore standard punctuation (bullets, dashes, quotes)
        non_ascii_alpha = sum(1 for c in reasoning_text if c.isalpha() and ord(c) > 127)
        if non_ascii_alpha > 10:
            rewards.append(FORMAT_PENALTY)
            continue
                    
        # Penalize wrong number of selections (too few or too many) linearly
        p_constraint = abs(valid_count - expected_total) * 1.5
        
        r_fin = (w_a * r_alpha) + (w_s * r_sharpe) + (w_d * r_drawdown) + (w_e * r_esg)
        
        if r_fin > 0:
            r_fin *= reward_multiplier
        # If r_fin < 0, do not shrink it. This prevents the model from skipping reasoning to minimize financial penalties.
            
        r_total = r_fin - p_constraint + depth_penalty + hallucination_penalty
        
        # Clip maximum negative reward to FORMAT_PENALTY (-15.0) to prevent reward hacking
        r_total = max(r_total, FORMAT_PENALTY)
        rewards.append(r_total)
        
    return torch.tensor(rewards, device=DEVICE, dtype=torch.float32)

# ==============================================================================
# 2. DATALOADER: STRICT REGEX TIER EXTRACTION
# ==============================================================================
def load_and_prep_data():
    with open(f"{PRISM_DIR}/sft_grpo_dataset.json", 'r') as f:
        dataset = json.load(f)
        
    db = torch.load(f"{PRISM_DIR}/PRISM_X_Latent_Universe.pt", map_location='cpu', weights_only=False)
    id_mapping = torch.load(f"{PRISM_DIR}/company_id_mapping.pt", weights_only=False)
    id_to_symbol = id_mapping['id_to_symbol']
    key_to_idx = {tuple(k): i for i, k in enumerate(db['keys'])}
    
    proj_data = torch.load(f"{PRISM_DIR}/projectors.pt", map_location='cpu', weights_only=False)
    missing_tokens = {k: v.to(DEVICE) for k, v in proj_data['missing_tokens'].items()}
    
    # 💥 Load the pre-computed 4-metric reward database
    rewards_db = torch.load(f"{PRISM_DIR}/grpo_reward_metrics.pt", map_location='cpu', weights_only=False)
    
    return dataset, db, id_to_symbol, key_to_idx, missing_tokens, rewards_db

def extract_query_leaves(query_text, year, db, id_to_symbol, key_to_idx):
    """
    Regex-based deterministic ordering of company latents to prevent target leakage.
    Leaves that are masked out are set to None so the Graph can inject the trainable missing tokens.
    """
    text_order_cids = re.findall(r'<Company_(\d+)>', query_text)
    
    company_leaves_list = []
    valid_cids = []
    dummy_to_real = {}
    anon_query = query_text
    
    # Use random 3-digit IDs (100-999) to prevent token collision with natural language.
    # - Sequential 0,1,2... collides with list indices / numbered steps
    # - 4-digit numbers get SPLIT by BPE tokenizer (6913 → "69","13") causing hallucination
    # - 3-digit numbers are single BPE tokens and won't be bisected
    dummy_pool = random.sample(range(100, 1000), len(text_order_cids))
    dummy_ids = [str(d) for d in dummy_pool]
    
    for i, cid in enumerate(text_order_cids):
        sym = id_to_symbol[int(cid)]
        
        dummy_id = dummy_ids[i]
        dummy_to_real[dummy_id] = cid
        # Use two-pass to prevent sequential collision bugs
        anon_query = re.sub(rf'<Company_{cid}>', f'<TEMP_{i}>', anon_query)
        
    for i, dummy_id in enumerate(dummy_ids):
        anon_query = re.sub(rf'<TEMP_{i}>', f'<Company_{dummy_id}>', anon_query)
        
    for i, cid in enumerate(text_order_cids):
        sym = id_to_symbol[int(cid)]
        dummy_id = dummy_ids[i]
        
        # O(1) Dictionary Lookup
        idx = key_to_idx.get((sym, year))
        if idx is None:
            idx = key_to_idx.get((sym, str(year)))
            
        if idx is None: continue
            
        valid_cids.append(dummy_id)
        leaves = {}
        for mod in ['fund', 'esg', 'price', 'sec_biz', 'sec_risk', 'sec_mda']:
            if db['masks'][mod][idx].item():
                leaves[mod] = db['embeddings'][mod][idx].to(DEVICE).float()
            else:
                leaves[mod] = None
                
        for m in range(12):
            mod_key = f"news_{m}"
            if db['masks']['news'][idx][m].item():
                leaves[mod_key] = db['embeddings']['news'][idx][m].to(DEVICE).float()
            else:
                leaves[mod_key] = None
                
        company_leaves_list.append(leaves)
        
    return company_leaves_list, valid_cids, dummy_to_real, anon_query

# ==============================================================================
# 3. CUSTOM GRPO LOOP
# ==============================================================================
def train_grpo(epochs=10, lr=1e-6, graph_lr=1e-4, G=4, epsilon=0.08, beta=0.2, max_new_tokens=2048, temperature=0.8, num_samples=1000, resume=None):
    print("="*70)
    print("1. LOADING MODELS & APPLYING LoRA")
    print("="*70)
    
    MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    
    # Load base model with SDPA (built-in memory efficient attention)
    base_llm = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch.bfloat16, 
        device_map=DEVICE,
        attn_implementation="sdpa"
    )
    
    # Enable Gradient Checkpointing for the massive 4096 context backprop
    base_llm.enable_input_require_grads()
    # base_llm.gradient_checkpointing_enable()  # DISABLED: We have 80GB VRAM. This yields a 30-40% backward pass speedup.
        
    # Apply LoRA to Policy Model including o_proj
    lora_config = LoraConfig(
        r=64, 
        lora_alpha=32, 
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,  # CRITICAL: Must be 0.0 for RLHF/GRPO to prevent artificial KL divergence between log_p and log_p_old
        bias="none",
        task_type="CAUSAL_LM"
    )
    policy_llm = get_peft_model(base_llm, lora_config)
    
    # Load Traversal Graph
    concept_tree = torch.load(f"{PRISM_DIR}/concept_tree.pt", map_location='cpu', weights_only=False)
    tree_struct = concept_tree['tree_structure']
    concept_embs = {k: v.float() for k, v in concept_tree['concept_embeddings'].items()}
    proj_data = torch.load(f"{PRISM_DIR}/projectors.pt", map_location='cpu', weights_only=False)
    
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
                    
    dataset, db, id_to_symbol, key_to_idx, missing_tokens, rewards_db = load_and_prep_data()

    graph = TraversalGraph(concept_tree['tree_structure'], 
                           concept_tree['concept_embeddings'], 
                           inter_to_leaves,
                           missing_tokens,
                           device=DEVICE).to(DEVICE)
    
    # Ensure Graph MLPs are trainable
    for param in graph.parameters():
        param.requires_grad = True
        
    # Wrap Policy Model
    agent = PRISMAgenticModel(policy_llm, tokenizer, graph, device=DEVICE)
    
    if resume and os.path.exists(resume):
        print(f"✅ RESUMING FROM GRPO CHECKPOINT: {resume} (Learning Rate reset to peak for escape velocity!)")
        agent.load_state_dict(torch.load(resume, map_location=DEVICE, weights_only=True), strict=False)
        # CRITICAL FIX: The checkpoint might contain collapsed biases from the end of Epoch 0.
        # Since we froze them in agent.py, load_state_dict just overwrote our frozen 0.0s with collapsed values!
        # The gate_biases will be zeroed out below to ensure dynamic routing.
    else:
        # Check current dir and notebooks/ dir for SFT checkpoints
        search_dirs = ['.', 'notebooks']
        sft_ckpts = []
        for d in search_dirs:
            if os.path.exists(d):
                sft_ckpts.extend([os.path.join(d, f) for f in os.listdir(d) if f.startswith('prism_x_sft_epoch_') and f.endswith('.pt')])
                
        if sft_ckpts:
            # Sort by epoch number
            latest_ckpt = max(sft_ckpts, key=lambda x: int(x.split('_')[-1].split('.')[0]))
            print(f"✅ Loading LATEST SFT Warm-Start Checkpoint from {latest_ckpt}...")
            agent.load_state_dict(torch.load(latest_ckpt, map_location=DEVICE, weights_only=True), strict=False)
        else:
            print("⚠️ WARNING: No SFT Checkpoint found! Starting GRPO from random initialization.")
            
    # CRITICAL FIX: Whether we loaded a GRPO resume or an SFT checkpoint, the loaded state_dict
    # forcefully overwrites our frozen 0.0 biases. We MUST manually purge them to guarantee dynamic routing.
    for param in agent.traversal_graph.gate_biases.values():
        param.data.zero_()

    # =========================================================================
    # 1.5 FROZEN REFERENCE AGENT (Full LLM + Graph, Per-Epoch Trust Region)
    # =========================================================================
    # The LLM and Graph are a SINGLE COUPLED SYSTEM. The graph produces 
    # Z_companies conditioned on h_query from the LLM. Splitting them creates 
    # incoherent reference distributions. We keep a full ref_agent and update 
    # it per-epoch so Z_company divergence never accumulates.
    # =========================================================================
    print("="*70)
    print("1.5 LOADING FROZEN REFERENCE AGENT (Full LLM + Graph, Per-Epoch Trust Region)")
    print("="*70)
    ref_base_llm = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch.bfloat16, 
        device_map=DEVICE,
        attn_implementation="sdpa"
    )
    ref_policy_llm = get_peft_model(ref_base_llm, lora_config)
    ref_graph = TraversalGraph(concept_tree['tree_structure'], 
                           concept_tree['concept_embeddings'], 
                           inter_to_leaves,
                           missing_tokens,
                           device=DEVICE).to(DEVICE)
    ref_agent = PRISMAgenticModel(ref_policy_llm, tokenizer, ref_graph, device=DEVICE)
    # Clone the ENTIRE active agent state (LLM + Graph, post-bias-zeroing)
    ref_agent.load_state_dict(agent.state_dict())
    ref_agent.eval()
    for param in ref_agent.parameters():
        param.requires_grad = False
    print(f"  ✅ Full ref_agent loaded (LLM + Graph). Will reset per-epoch.")

        
    # DECOUPLED OPTIMIZER: The LLM LoRA needs 1e-5, but the Graph MLPs and Biases 
    # need 1e-3 to break out of their uniform initialization of 0.5.
    graph_params = []
    llm_params = []
    for name, param in agent.named_parameters():
        if not param.requires_grad:
            continue
        if 'traversal_graph' in name:
            graph_params.append(param)
        else:
            llm_params.append(param)
            
    optimizer = torch.optim.AdamW([
        {'params': llm_params, 'lr': lr},
        {'params': graph_params, 'lr': graph_lr, 'weight_decay': 0.01}
    ])
    num_training_steps = epochs * num_samples
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=num_training_steps)
    
    print("="*70)
    print("2. STARTING GRPO OPTIMIZATION")
    print("="*70)
    
    # Initialize JSONL logger
    log_file = open("grpo_training_logs.jsonl", "a")
    
    # Parse start_epoch from resume path if applicable
    start_epoch = 0
    if resume and '_epoch_' in resume:
        try:
            start_epoch = int(resume.split('_epoch_')[-1].split('.pt')[0]) + 1
        except:
            pass

    try:
        # 7. GRPO Loop
        for epoch in range(start_epoch, start_epoch + epochs):
            torch.cuda.empty_cache()
            # Shuffle a copy of the dataset at the start of each epoch to uniformly mix sparse/dense queries
            shuffled_dataset = list(dataset)
            random.shuffle(shuffled_dataset)
            
            step = 0
            dataset_idx = 0
            while step < num_samples and dataset_idx < len(shuffled_dataset):
                sample = shuffled_dataset[dataset_idx]
                dataset_idx += 1
                
                query_text = sample['query']
                year = int(sample['year'])
                task = sample['task_type']
                
                # CURRICULUM GATING: 
                # For proof of concept and stable curriculum learning, we cap the query 
                # complexity at 20 companies to guarantee format stability during early GRPO.
                n_companies = len(re.findall(r'<Company_\d+>', query_text))
                if n_companies > 20:
                    print(f"Skipping query with {n_companies} companies to prevent format collapse.")
                    continue
                
                # 1. Regex Extract in exact order and anonymize IDs
                leaves_list, valid_cids, dummy_to_real, anon_query = extract_query_leaves(query_text, year, db, id_to_symbol, key_to_idx)
                if len(leaves_list) == 0: continue
                
                # Use the anonymized query for the model prompt
                query_text = anon_query
                
                # 2. Prepare Dynamic System Prompt
                example_ids = valid_cids[:3] if len(valid_cids) >= 3 else valid_cids
                id_list_str = ', '.join(example_ids)
                
                format_guide = ""
                if task == 'directional_prediction':
                    format_guide = " You must end your response with exactly <selection>BUY</selection> or <selection>SELL</selection>."
                elif task == 'pairwise_comparison':
                    format_guide = f" You must end your response with exactly <selection>[WINNER_ID]</selection> where WINNER_ID is the company number from the query (e.g. {example_ids[0]})."
                elif task == 'long_short':
                    format_guide = f" You must end your response with exactly <longs>[comma-separated company IDs]</longs> and <shorts>[comma-separated company IDs]</shorts> using ONLY the company numbers from the query above (e.g. {id_list_str})."
                elif task == 'risk_screening':
                    format_guide = f" You must end your response with exactly <flagged>[comma-separated company IDs]</flagged> using ONLY the company numbers from the query above (e.g. {id_list_str})."
                    
                user_instructions = (
                    f"\n\nPlease analyze the query based on your financial expertise. {sample['constraint']}\n"
                    f"First, think step-by-step about the financial metrics, risk profile, and momentum.\n"
                    f"Then, provide your final answer. {format_guide}"
                )
                query_text = query_text + user_instructions
                sys_prompt = (
                    "You are a thoughtful quantitative financial analyst. "
                    "You always reason step-by-step within a <think> block about financial metrics, "
                    "risk, and momentum before making a final portfolio decision."
                )

                # 3. Generate G trajectories in Micro-Batches to save KV Cache VRAM
                responses = []
                generated_ids_list = []
                chunk_size = 4  # CHANGED: Maximizing generation parallelism on A100
                
                with torch.no_grad():
                    for _ in range(0, G, chunk_size):
                        batch_G = min(chunk_size, G - len(responses))
                        
                        b_resp, b_tr, b_ids = agent.generate_response(
                            query_text, leaves_list, sys_prompt, 
                            max_new_tokens=max_new_tokens, temperature=temperature, 
                            num_return_sequences=batch_G
                        )
                        
                        if batch_G == 1:
                            b_resp = [b_resp]
                            b_ids = [b_ids]
                            trace_single = b_tr
                        else:
                            trace_single = b_tr[0]
                            
                        eos_id = agent.tokenizer.eos_token_id
                        
                        for idx_in_batch in range(batch_G):
                            gen_ids = b_ids[idx_in_batch]
                            # Find eos to truncate
                            eos_positions = (gen_ids == eos_id).nonzero(as_tuple=True)[0]
                            if len(eos_positions) > 0:
                                gen_len = eos_positions[0] + 1
                                gen_ids = gen_ids[:gen_len]
                            
                            responses.append(b_resp[idx_in_batch])
                            generated_ids_list.append(gen_ids)
                            
                torch.cuda.empty_cache()  # Strategic clear after KV-cache heavy generation
                
                messages = []
                if sys_prompt:
                    messages.append({"role": "system", "content": sys_prompt})
                messages.append({"role": "user", "content": query_text})
                prompt_text = agent.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompt_inputs = agent.tokenizer(prompt_text, return_tensors="pt").to(DEVICE)
                
                # Precompute ref_h_query ONCE per step (frozen model, doesn't change)
                with torch.no_grad():
                    ref_h_query_outputs = ref_agent.llm(input_ids=prompt_inputs.input_ids, output_hidden_states=True)
                    ref_h_query = ref_h_query_outputs.hidden_states[-1][0, -1, :].float()
                    del ref_h_query_outputs
                    
                # Save trace for logging (without heavy attention tensors)
                trace_for_log = {k: v for k, v in trace_single.items() if k != 'all_raw_attns'}
                        
                # 4. Compute Rewards & Advantage
                rewards = compute_rewards(responses, sample, rewards_db, id_to_symbol, valid_cids, dummy_to_real)
                advantage = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
                
                # DYNAMIC SAMPLING: Handle groups where all rewards are identical.
                if rewards.std() < 1e-6:
                    if rewards[0] >= 0.0:
                        advantage = torch.zeros_like(rewards)
                        print(f"  ⚠️  Step {step} Zero Variance (all {G} rewards = {float(rewards[0]):.2f}). Correct mode, Adv = 0.0.")
                    else:
                        advantage = torch.full_like(rewards, -1.0)
                        print(f"  ⚠️  Step {step} Zero Variance (all {G} rewards = {float(rewards[0]):.2f}). Forcing Adv = -1.0 to break mode collapse.")
                
                
                # 5. GRPO Update (Token-level PPO Clip + KL Penalty)
                PPO_EPOCHS = 2
                
                total_gen_tokens = sum(g.shape[0] for g in generated_ids_list)
                step_loss_val = 0.0
                
                log_p_old_list = [None] * G
                ref_log_p_list = [None] * G
                
                for ppo_epoch in range(PPO_EPOCHS):
                    optimizer.zero_grad()
                    epoch_loss_val = 0.0
                    
                    # Compute h_query FRESH for each PPO epoch because optimizer.step() modifies weights in-place
                    h_query_outputs = agent.llm(input_ids=prompt_inputs.input_ids, output_hidden_states=True)
                    h_query_ref = h_query_outputs.hidden_states[-1][0, -1, :].float()
                    del h_query_outputs
                    
                    # Create a leaf version of h_query to accumulate routing gradients from the G trajectories
                    h_query_detached = h_query_ref.detach().clone().requires_grad_(True)
                    
                    for i in range(G):
                        gen_ids = generated_ids_list[i]
                        A_i = advantage[i]
                        
                        # Forward pass through Policy Model (With Gradients)
                        log_p, full_embeds, resp_ids, b_traces = agent.get_log_probs(query_text, leaves_list, sys_prompt, gen_ids, precomputed_h_query=h_query_detached)
                        del full_embeds  # Free immediately
                        
                        if ppo_epoch == 0:
                            log_p_old = log_p.detach()
                            log_p_old_list[i] = log_p_old
                            
                            # TRUE KL Reference: Full ref_agent (LLM + Graph) with precomputed ref_h_query.
                            # This measures total policy drift (LLM text + Graph routing) within the epoch.
                            with torch.no_grad():
                                ref_log_p_i, ref_fe, _, _ = ref_agent.get_log_probs(query_text, leaves_list, sys_prompt, gen_ids, precomputed_h_query=ref_h_query)
                                del ref_fe
                            ref_log_p_list[i] = ref_log_p_i.detach()
                        else:
                            log_p_old = log_p_old_list[i]
                        
                        ref_log_p = ref_log_p_list[i]
                            
                        # GRPO Loss Calculation (ratio = exp(log_p - log_p_old))
                        ratio = torch.exp(log_p - log_p_old)
                        
                        surr1 = ratio * A_i
                        # ASYMMETRIC CLIPPING: Jump hard toward good trajectories (wide clip),
                        # but take tiny steps away from bad ones (tight clip) to prevent drift.
                        if A_i.item() >= 0:
                            # Use the passed-in epsilon (e.g., 0.4) for large positive steps
                            surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * A_i
                        else:
                            # Tightly clip negative rewards (e.g., 0.05) to prevent breaking the model
                            eps_neg = 0.05
                            surr2 = torch.clamp(ratio, 1.0 - eps_neg, 1.0 + eps_neg) * A_i
                        
                        # Safe Exponential KL Divergence (clamp-based)
                        log_ratio = ref_log_p - log_p
                        threshold = 1.0
                        clamped_ratio = torch.clamp(log_ratio, max=threshold)
                        exp_val = torch.exp(clamped_ratio) + torch.exp(torch.tensor(threshold, device=log_ratio.device)) * (log_ratio - clamped_ratio)
                        kl = exp_val - log_ratio - 1.0
                        
                        # Maximize surrogate objective -> Minimize negative surrogate
                        loss_i = - (torch.min(surr1, surr2).sum() - beta * kl.sum())
                        
                        # --- GRAPH ROUTING REGULARIZERS ---
                        if len(b_traces) > 0:
                            indiv_neg_entropy = 0.0
                            num_nodes = 0
                            
                            node_names = set()
                            for t in b_traces:
                                if 'all_raw_attns' in t:
                                    node_names.update(t['all_raw_attns'].keys())
                                    
                            for node_name in node_names:
                                node_entropies = []
                                for t in b_traces:
                                    if 'all_raw_attns' in t and node_name in t['all_raw_attns']:
                                        attn = t['all_raw_attns'][node_name]
                                        node_entropies.append(torch.sum(attn * torch.log(attn + 1e-9)))
                                if node_entropies:
                                    indiv_neg_entropy += torch.stack(node_entropies).sum()
                                    num_nodes += len(node_entropies)
                                    
                            if num_nodes > 0:
                                indiv_neg_entropy /= num_nodes
                            
                            total_steps = epochs * num_samples
                            global_step = (epoch - start_epoch) * num_samples + step
                            alpha = 0.1 * max(0.0, 1.0 - global_step / total_steps)
                            
                            # Use max_new_tokens to provide static gradient scale without encouraging token hacking
                            routing_loss = (alpha * indiv_neg_entropy * 2048.0) / G
                            loss_i = loss_i + routing_loss
                        # ----------------------------------
                        
                        # CRITICAL FIX: GRPO divides by G, not by total sequence length
                        loss_i_scaled = loss_i / G
                        loss_i_scaled.backward(retain_graph=False)
                        
                        epoch_loss_val += loss_i_scaled.item()
                        
                        del log_p, resp_ids, b_traces, ratio, surr1, surr2, log_ratio, kl, loss_i, loss_i_scaled
                        torch.cuda.empty_cache()  # Strategic clear to prevent fragmentation during the 4 backprops
                        
                    # -------------------------------------------------------------------------
                    # CRITICAL: Manually inject the accumulated routing gradients back into the LLM!
                    # -------------------------------------------------------------------------
                    if h_query_detached.grad is not None:
                        h_query_ref.backward(h_query_detached.grad)  # No retain_graph needed!
                        
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                    optimizer.step()
                    
                scheduler.step()
                step_loss_val = epoch_loss_val
                torch.cuda.empty_cache()
                
                # 6. Write JSON Logs (One JSON object per trajectory)
                for i in range(G):
                    log_entry = {
                        "epoch": epoch,
                        "step": step,
                        "trajectory_idx": i,
                        "task": task,
                        "query": query_text,
                        "trace": trace_for_log,
                        "response": responses[i],
                        "reward": float(rewards[i]),
                        "advantage": float(advantage[i]),
                        "step_loss": step_loss_val,
                        "mean_reward": float(rewards.mean().item())
                    }
                    log_file.write(json.dumps(log_entry) + "\n")
                log_file.flush()
                
                if True: # Print every step for the notebook smoke test
                    current_lr = scheduler.get_last_lr()[0]
                    print(f"\n{'='*80}")
                    print(f"Epoch {epoch} | Step {step} | Mean Reward: {rewards.mean().item():.4f} | Loss: {step_loss_val:.4f} | LR: {current_lr:.2e}")
                    print(f"Task: {task}")
                    print(f"Query: {query_text}")
                    print("-" * 80)
                    
                    # Full verbosity for Trajectory 0
                    print(f"Trajectory 0 Reward: {float(rewards[0])} | Advantage: {float(advantage[0]):.4f}")
                    print("\n--- RAW MODEL RESPONSE (Reasoning & Selection) ---")
                    print(responses[0])
                    print("--------------------------------------------------")
                    
                    # Trace Verbosity for Average Traversal
                    if len(trace_single) > 0:
                        trace0 = trace_single
                        print("\n--- TRAVERSAL GRAPH (Query Average) ---")
                        
                        # Sort nodes by gate value to see what fired hardest
                        sorted_gates = sorted(
                            [item for item in trace0.items() if 'gate' in item[1]], 
                            key=lambda x: x[1]['gate'], 
                            reverse=True
                        )
                        
                        for k, v in sorted_gates:
                            print(f"  [{v['gate']:.4f}] {k}")
                            if 'composition' in v:
                                comp_str = ", ".join([f"{comp_k}: {comp_v:.2f}" for comp_k, comp_v in v['composition'].items()])
                                print(f"         ↳ Fusion: {comp_str}")
                                
                        if 'root' in trace0:
                           print("\n  [ROOT COMPOSITION]")
                           comp_str = ", ".join([f"{comp_k}: {comp_v:.2f}" for comp_k, comp_v in trace0['root']['composition'].items()])
                           print(f"         ↳ Fusion: {comp_str}")
                            
                    print(f"{'='*80}\n")
                
                step += 1
                
            # Checkpoint ONLY trainable parameters to save disk space
            trainable_state_dict = {
                k: v.cpu() for k, v in agent.named_parameters() if v.requires_grad
            }
            torch.save(trainable_state_dict, f"prism_x_grpo_epoch_{epoch}.pt")
            print(f"=== Saved trainable parameters checkpoint for Epoch {epoch} ===")
            
            # PER-EPOCH TRUST REGION RESET: Update the FULL frozen ref_agent to the current policy.
            # This means the KL penalty resets to 0 at the start of each new epoch.
            # The model can learn freely within an epoch, but the trust region prevents catastrophic drift.
            ref_agent.load_state_dict(agent.state_dict())
            ref_agent.eval()
            print(f"🔄 Reference agent (LLM + Graph) updated to Epoch {epoch} policy (trust region reset)")
            
    finally:
        log_file.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args, _ = parser.parse_known_args()
    train_grpo(resume=args.resume)
