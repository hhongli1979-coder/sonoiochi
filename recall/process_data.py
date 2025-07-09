import os
import json
import random
from datasets import load_dataset


def load_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = [json.loads(line.strip()) for line in f]
    return data

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for example in data:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

def create_dataset(dataset_name, sub_dataset_name, data_dir, num_shots=1):
    assert dataset_name == "wikimia", "Unknown Dataset"

    dataset_folder = os.path.join(data_dir, f"wikimia_{sub_dataset_name}")
    member_data_path = os.path.join(dataset_folder, "member.jsonl")
    nonmember_data_path = os.path.join(dataset_folder, "nonmember.jsonl")

    if os.path.exists(dataset_folder):
        member_data = load_jsonl(member_data_path)
        nonmember_data = load_jsonl(nonmember_data_path)
    else:
        dataset = load_dataset("swj0419/WikiMIA", split=f"WikiMIA_length{sub_dataset_name}")
        member_data = []
        nonmember_data = []
        for data in dataset:
            if data["label"] == 1:
                member_data.append(data["input"])
            elif data["label"] == 0:
                nonmember_data.append(data["input"])
        
        # shuffle the datasets
        random.shuffle(member_data)
        random.shuffle(nonmember_data)
        
        # save the original datasets
        os.makedirs(dataset_folder, exist_ok=True)
        save_jsonl(member_data, member_data_path)
        save_jsonl(nonmember_data, nonmember_data_path)

    nonmember_prefix = nonmember_data[:num_shots]
    nonmember_data = nonmember_data[num_shots:]
    member_prefix = member_data[:num_shots]
    member_data = member_data[num_shots:]

    full_data = []
    # binary classification, the data need to be balanced. 
    for nonmember, member in zip(nonmember_data, member_data):
        full_data.append({"input": nonmember, "label": 0})
        full_data.append({"input": member, "label": 1})
    
    return full_data, nonmember_prefix, member_prefix