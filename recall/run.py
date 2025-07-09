import os
import random
from tqdm import tqdm
import zlib
import numpy as np
import openai   
import mindspore as ms
import mindspore.ops as ops
from mindformers import AutoModelForCausalLM, AutoTokenizer
from mindformers import set_seed

from options import Options
from process_data import create_dataset
from eval import *
from visualization import analyze_final_results


def load_model(name, use_float16=True):
    model = AutoModelForCausalLM.from_pretrained(name)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model.eval()
    return model, tokenizer

def api_key_setup(key_path):
    openai.api_key = open(key_path, "r").read()

def fix_seed(seed: int = 0):
    ms.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    set_seed(seed)

def get_ll(sentence, model, tokenizer):
    input_ids = ms.Tensor(tokenizer.encode(sentence)).unsqueeze(0)
    outputs = model(input_ids, labels=input_ids)
    loss, logits = outputs[:2]
    return get_all_prob(input_ids, loss, logits)

def get_conditional_ll(input_text, target_text, model, tokenizer):
    input_encodings = tokenizer(input_text)
    target_encodings = tokenizer(target_text)
    concat_ids = ops.cat((input_encodings.input_ids, target_encodings.input_ids), axis=1)
    labels = concat_ids.clone()
    labels[:, : input_encodings.input_ids.size(1)] = -100
    outputs = model(concat_ids, labels=labels)
    loss, logits = outputs[:2]
    return get_all_prob(labels, loss, logits)

def get_all_prob(input_ids, loss, logits):
    probabilities = ops.log_softmax(logits, axis=-1)
    all_prob = []
    input_ids_processed = input_ids[0][1:]
    for i, token_id in enumerate(input_ids_processed):
        probability = probabilities[0, i, token_id].item()
        all_prob.append(probability)
    ll = -loss.item()  # log-likelihood
    ppl = ops.exp(loss).item()
    prob = ops.exp(-loss).item()
    return prob, ll , ppl, all_prob, loss.item()

def inference(model, tokenizer, target_data, prefix, num_shots, ex):
    pred = {}
    
    # unconditional log-likelihood
    ll = get_ll(target_data, model, tokenizer)[1]
     
    # ReCaLL
    if int(num_shots) != 0:   
        # conditional log-likelihood with prefix     
        ll_nonmember = get_conditional_ll("".join(prefix), target_data, model, tokenizer)[1]
        pred["recall"] = ll_nonmember / ll 

    # baselines 
    input_ids = ms.Tensor(tokenizer.encode(target_data)).unsqueeze(0)
    outputs = model(input_ids, labels=input_ids)
    _, logits = outputs[:2]

    # loss and zlib
    pred["ll"] = ll
    pred["zlib"] = ll / len(zlib.compress(bytes(target_data, "utf-8")))

    # For mink and mink++
    input_ids = input_ids[0][1:].unsqueeze(-1)
    probs = ops.softmax(logits[0, :-1], axis=-1)
    log_probs = ops.log_softmax(logits[0, :-1], axis=-1)
    token_log_probs = log_probs.gather(dim=-1, index=input_ids).squeeze(-1)
    mu = (probs * log_probs).sum(-1)
    sigma = (probs * ops.square(log_probs)).sum(-1) - ops.square(mu)

    ## mink
    for ratio in [0.2]:
        k_length = int(len(token_log_probs) * ratio)
        topk = np.sort(token_log_probs.cpu())[:k_length]
        pred[f"mink_{ratio}"] = np.mean(topk).item()
        
    ## mink++
    mink_plus = (token_log_probs - mu) / sigma.sqrt()
    for ratio in [0.2]:
        k_length = int(len(mink_plus) * ratio)
        topk = np.sort(mink_plus.cpu())[:k_length]
        pred[f"mink++_{ratio}"] = np.mean(topk).item()

    ex["pred"] = pred
    return ex

def generate_prompt(example):
    return f"Generate a passage that is similar to the given text in length, domain, and style.\nGiven text:{example}\nPassage :"

def get_completion(prompt):
    message = [{"role": "user", "content": prompt}]
    responses = openai.ChatCompletion.create(
        model="gpt-4o",
        messages=message,
        max_tokens=1024,
        temperature=1,
    )
    return responses.choices[0]["message"]["content"]

def gpt_synthetic_prefix(original_prefixes):
    # default generate synthetic prefix from non-member data
    synthetic_prefixes = []
    for original_prefix in original_prefixes:
        prompt = generate_prompt(original_prefix)
        response = get_completion(prompt)      
        synthetic_prefixes.append(response)
    return synthetic_prefixes

    
def process_prefix(target_model, prefix, avg_length, pass_window, total_shots):
    if pass_window:
        return prefix
    max_length = model.config.max_position_embeddings if "mamba" not in target_model else 2048
    token_counts = [len(tokenizer.encode(shot)) for shot in prefix]
    target_token_count = avg_length
    total_tokens = sum(token_counts) + target_token_count
    if total_tokens <= max_length:
        return prefix
    # Determine the maximum number of shots that can fit within the max_length
    max_shots = 0
    cumulative_tokens = target_token_count
    for count in token_counts:
        if cumulative_tokens + count <= max_length:
            max_shots += 1
            cumulative_tokens += count
        else:
            break
    # Truncate the prefix to include only the maximum number of shots
    truncated_prefix = prefix[-max_shots:]
    total_shots = max_shots
    return truncated_prefix

def evaluate_data(test_data, model, tokenizer, prefix, total_shots, pass_window, synehtic_prefix):
    all_output = []
    if int(total_shots) != 0:   
        avg_length = int(np.mean([len(tokenizer.encode(ex["input"])) for ex in test_data])) 
        prefix = process_prefix(target_model, prefix, avg_length, pass_window, total_shots) 
        if synehtic_prefix:
            prefix = gpt_synthetic_prefix(prefix)
    for ex in tqdm(test_data):
        new_ex = inference(model, tokenizer, ex["input"], prefix, total_shots, ex)
        all_output.append(new_ex)
    return all_output

if __name__ == "__main__":
    fix_seed(42)
    args = Options()
    args = args.parser.parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    dataset = args.dataset
    target_model = args.target_model
    ref_model = args.ref_model
    sub_dataset = args.sub_dataset
    num_shots = args.num_shots
    pass_window = args.pass_window
    synehtic_prefix = args.synehtic_prefix
    api_key_path = args.api_key_path

    if synehtic_prefix and api_key_path is not None:
        api_key_setup(api_key_path)

    # process and prepare the data
    full_data, nonmember_prefix, member_prefix = create_dataset(dataset, sub_dataset, data_dir, num_shots)

    # load models
    model, tokenizer = load_model(target_model)

    # evaluate the data
    all_output = evaluate_data(full_data, model, tokenizer, nonmember_prefix, num_shots, pass_window, synehtic_prefix)
    
    # save the results
    all_output_path = os.path.join(output_dir, f"{dataset}", f"{target_model.split('/')[1]}_{ref_model.split('/')[1]}", f"{sub_dataset}", f"{num_shots}_shot_{sub_dataset}.json")
    os.makedirs(os.path.dirname(all_output_path), exist_ok=True)
    dump_jsonl(all_output, all_output_path)
    print(f"Saved results to {all_output_path}")
    
    # evaluate the results
    fig_fpr_tpr(all_output, all_output_path)        
    
    # result visualizations to show 0 to n shot results - make sure you have these results 
    analyze_final_results(os.path.join(output_dir, f"{dataset}", f"{target_model.split('/')[1]}_{ref_model.split('/')[1]}", f"{sub_dataset}"), show_values=True)
