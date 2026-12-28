import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import get_peft_model, LoraConfig, TaskType
from traversal.agent import TraversalGraph, PRISMAgenticModel
from train.grpo_train import load_and_prep_data, extract_query_leaves
from torch.optim import AdamW
import json
import os

def train_sft(epochs=5, lr=2e-5, num_samples=3000):
    DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"
    
    print("Initializing SFT Warm-Start Pipeline...")
    
    PRISM_DIR = "/home/kunal/hardik/PRISM_X"
    
    # 1. Load Data
    dataset, db, id_to_symbol, key_to_idx, missing_tokens, _ = load_and_prep_data()
    dataset = dataset[:num_samples]
    
    # 2. Load Models
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    tokenizer.pad_token = tokenizer.eos_token
    
    base_llm = AutoModelForCausalLM.from_pretrained(
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 
        torch_dtype=torch.bfloat16,
        device_map=DEVICE
    )
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    policy_llm = get_peft_model(base_llm, lora_config)
    
    # 3. Graph Setup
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
    
    traversal_graph = TraversalGraph(tree_struct, concept_embs, inter_to_leaves, missing_tokens, device=DEVICE)
    agent = PRISMAgenticModel(policy_llm, tokenizer, traversal_graph, device=DEVICE)
    
    optimizer = AdamW(filter(lambda p: p.requires_grad, agent.parameters()), lr=lr)
    
    num_training_steps = epochs * len(dataset)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=num_training_steps)
    
    # 4. SFT Loop
    print("Starting SFT Phase: Forcing Model to read Z_company latents (Real Grounding without dummy traces).")
    
    for epoch in range(epochs):
        for step, sample in enumerate(dataset):
            query_text = sample['query']
            task = sample['task_type']
            year = int(sample['year'])
            
            leaves_list, valid_cids = extract_query_leaves(query_text, year, db, id_to_symbol, key_to_idx)
            if not leaves_list: continue
            
            # The dataset already formats the ground_truth_answer as perfect XML!
            target_str = sample['ground_truth_answer']
                
            sys_prompt = (
                f"You are an expert quantitative financial analyst AI. {sample['constraint']} "
                f"Output your final answer inside XML tags exactly. Do not provide reasoning."
            )
            
            optimizer.zero_grad()
            
            # Forward Pass Logic for SFT
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": query_text}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
            
            # The target is PURE XML + EOS token. No fake reasoning traces.
            target_str = target_str + tokenizer.eos_token
            
            # Get Traversal Key (h_query) from the base prompt, matching GRPO exactly
            outputs = policy_llm(input_ids=inputs.input_ids, output_hidden_states=True)
            h_query = outputs.hidden_states[-1][0, -1, :].float()
            
            # Run Graph
            Z_companies = []
            for leaves in leaves_list:
                Z, _ = traversal_graph(h_query, leaves)
                Z_companies.append(Z)
                
            word_embeddings = policy_llm.get_input_embeddings()(inputs.input_ids)
            if Z_companies:
                Z_tensor = torch.stack(Z_companies).unsqueeze(0).to(policy_llm.dtype) 
                bos_token = word_embeddings[:, :1, :]
                rest_tokens = word_embeddings[:, 1:, :]
                inputs_embeds = torch.cat([bos_token, Z_tensor, rest_tokens], dim=1)
            else:
                inputs_embeds = word_embeddings
                
            # Tokenize Targets
            target_inputs = tokenizer(target_str, return_tensors="pt", add_special_tokens=False).to(DEVICE)
            target_embeds = policy_llm.get_input_embeddings()(target_inputs.input_ids)
            
            full_embeds = torch.cat([inputs_embeds, target_embeds], dim=1)
            
            # Model Forward
            outputs = policy_llm(inputs_embeds=full_embeds)
            logits = outputs.logits
            
            # Standard Cross Entropy Loss
            prompt_len = inputs_embeds.shape[1]
            shift_logits = logits[:, prompt_len - 1 : -1, :].contiguous()
            shift_labels = target_inputs.input_ids.contiguous()
            
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            if step % 10 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"SFT Epoch {epoch} | Step {step} | Loss: {loss.item():.4f} | LR: {current_lr:.2e} | Output: {target_str.replace(chr(10), ' ')}")
                
        # Checkpoint Trainable Parameters
        trainable_state_dict = {
            k: v.cpu() for k, v in agent.named_parameters() if v.requires_grad
        }
        torch.save(trainable_state_dict, f"prism_x_sft_epoch_{epoch}.pt")
        print(f"=== Saved SFT checkpoint for Epoch {epoch} ===")

if __name__ == "__main__":
    train_sft()
