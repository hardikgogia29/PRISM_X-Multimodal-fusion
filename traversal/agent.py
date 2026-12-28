import torch
import torch.nn as nn
import torch.nn.functional as F
import re
from transformers import LogitsProcessor, LogitsProcessorList

class TraversalGraph(nn.Module):
    def __init__(self, tree_struct, concept_embs, intermediate_to_leaves, missing_tokens_dict, embed_dim=4096, device=None):
        super().__init__()
        if device is None:
            device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.tree = tree_struct
        self.concept_keys = list(concept_embs.keys())
        self.concept_embs = nn.ParameterDict({
            k: nn.Parameter(v.clone().to(device)) for k, v in concept_embs.items()
        })
        self.inter_to_leaves = intermediate_to_leaves
        self.embed_dim = embed_dim
        
        # Wire missingness tokens into the computational graph so they learn during RL
        self.missing_tokens = nn.ParameterDict({
            k: nn.Parameter(v.clone().to(device)) for k, v in missing_tokens_dict.items()
        })
        
        self.gate_biases = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(0.0), requires_grad=False) for name in tree_struct.keys()
        })
        self.gate_temperature = nn.Parameter(torch.tensor(0.7))
        self.comp_temperature = nn.Parameter(torch.tensor(1.0))
        self.attn_mlps = nn.ModuleDict()
        
        # Setup attention MLPs for root and complex nodes
        complex_nodes = [n for n, info in tree_struct.items() if info['level'] == 'complex']
        self.attn_mlps['root'] = nn.Sequential(nn.Linear(embed_dim * 2, 1024), nn.GELU(), nn.Linear(1024, 1))
        for c_node in complex_nodes:
            self.attn_mlps[c_node] = nn.Sequential(nn.Linear(embed_dim * 2, 1024), nn.GELU(), nn.Linear(1024, 1))
            
        for i_node, leaf_list in intermediate_to_leaves.items():
            if len(leaf_list) > 1:
                self.attn_mlps[i_node] = nn.Sequential(nn.Linear(embed_dim * 2, 1024), nn.GELU(), nn.Linear(1024, 1))

    def forward(self, h_query, leaves):
        trace, gates = {}, {}
        trace['all_raw_attns'] = {}
        
        # A. TOP-DOWN GATING (Triggered by query semantic intent)
        # Prevent temperature from hitting 0 or going negative during backprop (which causes NaN gradients)
        # CRITICAL UPDATE: Clamp minimum to 1.5 to soften the sigmoid while still allowing query-dependent gating dynamics.
        gate_temp = torch.clamp(self.gate_temperature, min=1.5)
        comp_temp = torch.clamp(self.comp_temperature, min=1.5)
        
        for name in self.concept_keys:
            emb = self.concept_embs[name]
            sim = (h_query * emb).sum(dim=-1) / (self.embed_dim ** 0.5)
            gate_val = torch.sigmoid(sim / gate_temp + self.gate_biases[name])
            gates[name] = gate_val
            trace[name] = {'gate': gate_val.item()}
            
        # B. BOTTOM-UP COMPOSITION
        inter_vals = {}
        for i_node, leaf_names in self.inter_to_leaves.items():
            gate = gates[i_node]
            
            # Phase 4.2 Conditional Pruning (soft during training, hard if needed for inference)
            # If the gate is extremely low, prune the branch entirely to save composition compute.
            if not leaf_names or (gate < 1e-3 and not self.training):
                inter_vals[i_node] = torch.zeros(self.embed_dim, device=h_query.device)
                continue
            if len(leaf_names) == 1:
                ln = leaf_names[0]
                l_val = leaves[ln] if leaves[ln] is not None else self.missing_tokens[ln]
                inter_vals[i_node] = gate * l_val
            else:
                attn_scores, leaf_tensors = [], []
                for ln in leaf_names:
                    l_val = leaves[ln] if leaves[ln] is not None else self.missing_tokens[ln]
                    attn_scores.append(self.attn_mlps[i_node](torch.cat([l_val, h_query])))
                    leaf_tensors.append(l_val)
                attn_weights = F.softmax(torch.cat(attn_scores) / comp_temp, dim=0)
                composed = sum(w * t for w, t in zip(attn_weights, leaf_tensors))
                inter_vals[i_node] = gate * composed
                trace[i_node]['composition'] = {ln: w.item() for ln, w in zip(leaf_names, attn_weights)}
                trace['all_raw_attns'][i_node] = attn_weights
                
        complex_vals = {}
        complex_nodes = [n for n, info in self.tree.items() if info['level'] == 'complex']
        for c_node in complex_nodes:
            gate = gates[c_node]
            children = [n for n, info in self.tree.items() if info.get('parent') == c_node]
            
            # Phase 4.2 Conditional Pruning for complex nodes
            if not children or (gate < 1e-3 and not self.training):
                complex_vals[c_node] = torch.zeros(self.embed_dim, device=h_query.device)
                continue
            attn_scores, child_tensors = [], []
            for child in children:
                c_val = inter_vals[child]
                attn_scores.append(self.attn_mlps[c_node](torch.cat([c_val, h_query])))
                child_tensors.append(c_val)
            attn_weights = F.softmax(torch.cat(attn_scores) / comp_temp, dim=0)
            composed = sum(w * t for w, t in zip(attn_weights, child_tensors))
            complex_vals[c_node] = gate * composed
            trace[c_node]['composition'] = {child: w.item() for child, w in zip(children, attn_weights)}
            trace['all_raw_attns'][c_node] = attn_weights

        attn_scores, child_tensors = [], []
        for c_node in complex_nodes:
            c_val = complex_vals[c_node]
            attn_scores.append(self.attn_mlps['root'](torch.cat([c_val, h_query])))
            child_tensors.append(c_val)
            
        root_attn = F.softmax(torch.cat(attn_scores) / comp_temp, dim=0)
        Z_company = sum(w * t for w, t in zip(root_attn, child_tensors))
        trace['root'] = {'composition': {c_node: w.item() for c_node, w in zip(complex_nodes, root_attn)}}
        trace['all_raw_attns']['root'] = root_attn
        # CRITICAL FIX: We do NOT use LayerNorm here. LayerNorm erases the magnitude 
        # of the vector. Since the gates operate by scaling magnitude up/down, 
        # LayerNorm was mathematically erasing the gating gradients to 0.0.
        return Z_company, trace

class PRISMAgenticModel(nn.Module):
    def __init__(self, llm, tokenizer, traversal_graph, device=None):
        super().__init__()
        if device is None:
            device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
        # Taking the model and tokenizer directly allows the training loop
        # to apply LoRA configurations before passing the model into the wrapper.
        self.llm = llm
        self.tokenizer = tokenizer
        self.traversal_graph = traversal_graph.to(device)
        self.device = device
        
        # Dynamically locate the transformer backbone and lm_head to avoid architecture-brittle access
        from peft import PeftModel
        if isinstance(self.llm, PeftModel):
            causal_lm = self.llm.base_model.model
        else:
            causal_lm = self.llm
            
        self.backbone = None
        for attr in ['model', 'transformer', 'backbone']:
            if hasattr(causal_lm, attr):
                self.backbone = getattr(causal_lm, attr)
                break
        if self.backbone is None:
            raise AttributeError("Could not dynamically find the transformer backbone")
            
        self.lm_head = getattr(causal_lm, 'lm_head', None)
        if self.lm_head is None:
            raise AttributeError("Could not dynamically find the lm_head")
        
    def generate_response(self, query, company_leaves_list, system_prompt="", max_new_tokens=4096, temperature=1.0, num_return_sequences=1):
        # 1. Prepare raw prompt WITH SYSTEM PROMPT
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})
        
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # 2. Pre-Pass to extract h_query (Extracted from the generation prompt token, avoiding <think> shift)
        with torch.no_grad():
            outputs = self.llm(input_ids=inputs.input_ids, output_hidden_states=True)
            h_query = outputs.hidden_states[-1][0, -1, :].float()
            
        # 3. Run Traversal for each company
        Z_companies, traces = [], []
        for leaves in company_leaves_list:
            Z, trace = self.traversal_graph(h_query, leaves)
            Z_companies.append(Z)
            traces.append(trace)
            
        # 4. Splice Latents directly into embeddings AFTER the BOS token
        word_embeddings = self.llm.get_input_embeddings()(inputs.input_ids)
        
        # We append the <think>\n embeddings physically here so the LLM is forced to reason,
        # but h_query remains aligned with SFT where <think> is omitted.
        think_inputs = self.tokenizer("<think>\nLet's think step-by-step:", return_tensors="pt", add_special_tokens=False).to(self.device)
        think_embeds = self.llm.get_input_embeddings()(think_inputs.input_ids)
        
        if Z_companies:
            Z_tensor = torch.stack(Z_companies).unsqueeze(0).to(self.llm.dtype) 
            bos_token = word_embeddings[:, :1, :]
            rest_tokens = word_embeddings[:, 1:, :]
            inputs_embeds = torch.cat([bos_token, Z_tensor, rest_tokens, think_embeds], dim=1)
            attention_mask = torch.ones((1, inputs_embeds.shape[1]), device=self.device)
        else:
            inputs_embeds = torch.cat([word_embeddings, think_embeds], dim=1)
            attention_mask = torch.ones((1, inputs_embeds.shape[1]), device=self.device)
            
        class BanTagsLogitsProcessor(LogitsProcessor):
            def __init__(self, tag_ids, ban_length):
                self.tag_ids = set(tag_ids)
                self.ban_length = ban_length
                self.step = 0
                
            def __call__(self, input_ids, scores):
                # If we haven't generated enough tokens, ban the tags
                if self.step < self.ban_length:
                    for tag_id in self.tag_ids:
                        scores[:, tag_id] = -float('inf')
                self.step += 1
                return scores
        
        # Tags to ban: <longs>, <shorts>, <flagged>, <selection>, WINNER, <
        # token IDs for '<' are 27, 29170, 82, 29. We'll just ban 27 and 29170.
        ban_ids = [27, 29170]
        logits_processor = LogitsProcessorList([BanTagsLogitsProcessor(ban_ids, ban_length=40)])

        # 5. Continuous Generation (Parallel Batching for G Sequences)
        gen_out = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,  # CRITICAL: Do not remove, prevents max_tokens looping
            do_sample=True,
            temperature=temperature,
            num_return_sequences=num_return_sequences,
            return_dict_in_generate=True,
            output_scores=True,
            logits_processor=logits_processor
        )
        
        # gen_out.sequences will have shape (num_return_sequences, gen_len)
        generated_ids_batch = gen_out.sequences
        
        responses = []
        resp_ids_list = []
        
        for i in range(num_return_sequences):
            resp_ids = generated_ids_batch[i]
            resp_text = self.tokenizer.decode(resp_ids, skip_special_tokens=True)
            response = resp_text.replace('Ġ', ' ').replace('Ċ', '\n').strip()
            # Append <think>\n manually
            response = "<think>\nLet's think step-by-step:" + response
            
            responses.append(response)
            resp_ids_list.append(resp_ids)
            
        if num_return_sequences == 1:
            return responses[0], traces[0], resp_ids_list[0]
            
        return responses, traces, resp_ids_list

    def build_prompt_embeds(self, query, company_leaves_list, system_prompt, h_query):
        """Build prompt embeddings from a precomputed h_query WITHOUT an extra forward pass.
        Returns (inputs_embeds, traces) where inputs_embeds includes [BOS, Z_companies, prompt, <think>\n].
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Run Traversal with precomputed h_query
        Z_companies = []
        traces = []
        for leaves in company_leaves_list:
            Z, trace = self.traversal_graph(h_query, leaves)
            Z_companies.append(Z)
            traces.append(trace)
            
        # Splice Latents and append <think>\n
        word_embeddings = self.llm.get_input_embeddings()(inputs.input_ids)
        think_inputs = self.tokenizer("<think>\nLet's think step-by-step:", return_tensors="pt", add_special_tokens=False).to(self.device)
        think_embeds = self.llm.get_input_embeddings()(think_inputs.input_ids)
        
        if Z_companies:
            Z_tensor = torch.stack(Z_companies).unsqueeze(0).to(self.llm.dtype) 
            bos_token = word_embeddings[:, :1, :]
            rest_tokens = word_embeddings[:, 1:, :]
            inputs_embeds = torch.cat([bos_token, Z_tensor, rest_tokens, think_embeds], dim=1)
        else:
            inputs_embeds = torch.cat([word_embeddings, think_embeds], dim=1)
            
        return inputs_embeds, traces

    def get_log_probs(self, query, company_leaves_list, system_prompt, generated_ids, precomputed_h_query=None):
        """Computes token-level log probabilities WITH gradients for GRPO training.
        If precomputed_h_query is provided, skips the redundant first forward pass.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # 1. Get h_query — reuse if precomputed, else forward pass
        if precomputed_h_query is not None:
            h_query = precomputed_h_query
        else:
            outputs = self.llm(input_ids=inputs.input_ids, output_hidden_states=True, use_cache=False)
            h_query = outputs.hidden_states[-1][0, -1, :].float()
        
        # 2. Run Traversal
        Z_companies = []
        traces = []
        for leaves in company_leaves_list:
            Z, trace = self.traversal_graph(h_query, leaves)
            Z_companies.append(Z)
            traces.append(trace)
            
        # 3. Splice Latents and append <think>\n
        word_embeddings = self.llm.get_input_embeddings()(inputs.input_ids)
        think_inputs = self.tokenizer("<think>\nLet's think step-by-step:", return_tensors="pt", add_special_tokens=False).to(self.device)
        think_embeds = self.llm.get_input_embeddings()(think_inputs.input_ids)
        
        if Z_companies:
            Z_tensor = torch.stack(Z_companies).unsqueeze(0).to(self.llm.dtype) 
            bos_token = word_embeddings[:, :1, :]
            rest_tokens = word_embeddings[:, 1:, :]
            inputs_embeds = torch.cat([bos_token, Z_tensor, rest_tokens, think_embeds], dim=1)
        else:
            inputs_embeds = torch.cat([word_embeddings, think_embeds], dim=1)
            
        # 4. Append Response Tokens (Directly using generated IDs prevents tokenization drift)
        resp_embeds = self.llm.get_input_embeddings()(generated_ids.unsqueeze(0))
        full_embeds = torch.cat([inputs_embeds, resp_embeds], dim=1)
        
        # 5. Forward Pass
        # MEMORY OPTIMIZATION: Use base model without applying lm_head to the prompt
        outputs = self.backbone(inputs_embeds=full_embeds, use_cache=False)
        hidden_states = outputs.last_hidden_state
        
        # 6. Extract token log-probs for the response section
        prompt_len = inputs_embeds.shape[1]
        
        # Only apply lm_head to the hidden states that predict the generated tokens
        # The hidden state at index t predicts token at index t+1
        resp_hidden_states = hidden_states[:, prompt_len - 1 : -1, :]
        resp_logits = self.lm_head(resp_hidden_states)
        
        # FUSED MEMORY EFFICIENT LOG-PROBS:
        # Avoid creating [batch, seq, vocab] logsumexp tensors which use GBs of VRAM
        target_ids = generated_ids.view(-1)
        token_log_probs = -F.cross_entropy(
            resp_logits.view(-1, resp_logits.size(-1)), 
            target_ids, 
            reduction='none'
        ).view(1, -1)
        
        return token_log_probs, full_embeds, generated_ids.unsqueeze(0), traces

    @staticmethod
    def parse_selection(response_text):
        """Extracts the selected companies or answers from all task-specific XML formats."""
        parsed = {
            'selection': re.findall(r'<selection>(.*?)</selection>', response_text, re.DOTALL),
            'longs': re.findall(r'<longs>(.*?)</longs>', response_text, re.DOTALL) or re.findall(r'longs\s*\[(.*?)\]', response_text, re.IGNORECASE),
            'shorts': re.findall(r'<shorts>(.*?)</shorts>', response_text, re.DOTALL) or re.findall(r'shorts\s*\[(.*?)\]', response_text, re.IGNORECASE),
            'flagged': re.findall(r'<flagged>(.*?)</flagged>', response_text, re.DOTALL) or re.findall(r'flagged\s*\[(.*?)\]', response_text, re.IGNORECASE)
        }
        
        # Fallback 1: JSON-like parsing if XML fails
        if not any(parsed.values()):
            parsed['selection'] = re.findall(r'"selection"\s*:\s*(?:\[(.*?)\].*?|"(.*?)")', response_text, re.DOTALL)
            parsed['longs'] = re.findall(r'"longs"\s*:\s*\[(.*?)\]', response_text, re.DOTALL)
            parsed['shorts'] = re.findall(r'"shorts"\s*:\s*\[(.*?)\]', response_text, re.DOTALL)
            parsed['flagged'] = re.findall(r'"flagged"\s*:\s*\[(.*?)\]', response_text, re.DOTALL)
            
            # Flatten tuples from selection regex
            parsed['selection'] = [item for sublist in parsed['selection'] for item in sublist if item]

        # Clean text by removing <think> block to prevent matching conversational reasoning in fallbacks
        clean_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL)

        # Fallback 2: Markdown/prose patterns (most common model failure mode)
        # Catches: "**Longs:** 895, 330", "Longs: [928, 941]", "longs: 928, 603"
        if not parsed.get('longs') and not parsed.get('shorts'):
            # Case-insensitive match for "Longs:" with optional markdown bold
            longs_matches = re.findall(r'\*{0,2}[Ll]ongs?\s*[:\-]?\s*\*{0,2}\s*[:\-]?\s*\[?([^\n\]]+)\]?', clean_text)
            shorts_matches = re.findall(r'\*{0,2}[Ss]horts?\s*[:\-]?\s*\*{0,2}\s*[:\-]?\s*\[?([^\n\]]+)\]?', clean_text)
            # Use [-1] to grab the LAST occurrence, ignoring conversational mentions of "long" earlier in the text
            if longs_matches:
                parsed['longs'] = longs_matches[-1].split(',')
            if shorts_matches:
                parsed['shorts'] = shorts_matches[-1].split(',')
        
        # Fallback for flagged (prose format)
        if not parsed.get('flagged'):
            flagged_matches = re.findall(r'\*{0,2}[Ff]lagged\s*[:\-]?\s*\*{0,2}\s*[:\-]?\s*\[?([^\n\]]+)\]?', clean_text)
            if flagged_matches:
                parsed['flagged'] = flagged_matches[-1].split(',')

        # Fallback for selection (prose format)
        if not parsed.get('selection'):
            winner_matches = re.findall(r'WINNER(?:_ID)?\s*=?\s*(\d+)', response_text, re.IGNORECASE)
            if winner_matches:
                parsed['selection'] = [winner_matches[-1]]
            else:
                decision_matches = re.findall(r'(?:[Ss]election|[Dd]ecision|[Rr]ecommendation|[Aa]ction)\s*:\s*\**([a-zA-Z\d]+)\**', response_text)
                if decision_matches:
                    parsed['selection'] = [decision_matches[-1]]
                else:
                    buysell = re.findall(r'\b(BUY|SELL)\b', response_text.upper())
                    if buysell:
                        parsed['selection'] = [buysell[-1]]
                        
        # Clean up brackets and split by commas for lists of IDs
        for k in parsed:
            if parsed[k]:
                parsed[k] = [parsed[k][-1]]
                
            cleaned = []
            for match in parsed[k]:
                # Remove brackets
                match_clean = match.replace('[', '').replace(']', '').strip()
                if not match_clean: continue
                # Split by commas
                items = [x.strip() for x in match_clean.split(',')]
                for item in items:
                    if item in ['BUY', 'SELL']:
                        cleaned.append(item)
                    else:
                        digits = re.search(r'\d+', item)
                        if digits:
                            cleaned.append(digits.group(0))
            parsed[k] = cleaned
            
        return parsed
