from collections import defaultdict
import collections
import logging
import unicodedata
import json
from tqdm import tqdm
import argparse
import pickle
import numpy as np
from transformers import BasicTokenizer
# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""utils"""

import gzip

logger = logging.getLogger(__name__)


def get_parse():
    """get parse function"""
    parser = argparse.ArgumentParser()

    # Environment
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--seq_len', type=int, default=512,
                        help="max sentence length")
    parser.add_argument("--get_reranker_data",
                        action='store_true',
                        help="Set this flag if you want to get reranker data from retrieved result")
    parser.add_argument("--run_reranker",
                        action='store_true',
                        help="Set this flag if you want to run reranker")
    parser.add_argument("--cal_reranker_metrics",
                        action='store_true',
                        help="Set this flag if you want to calculate rerank metrics")
    parser.add_argument("--select_reader_data",
                        action='store_true',
                        help="Set this flag if you want to select reader data")
    parser.add_argument("--run_reader",
                        action='store_true',
                        help="Set this flag if you want to run reader")
    parser.add_argument("--cal_reader_metrics",
                        action='store_true',
                        help="Set this flag if you want to calculate reader metrics")
    parser.add_argument('--dev_gold_file',
                        type=str,
                        default="dataset/original/hotpot_dev_fullwiki_v1.json",
                        help='file of dev ground truth')
    parser.add_argument('--wiki_db_file',
                        type=str,
                        default="dataset/original/enwiki_offset.db",
                        help='wiki_database_file')
    parser.add_argument('--albert_model_path',
                        type=str,
                        default="checkpoint/albert-xxlarge/",
                        help='model path of huggingface albert-xxlarge')

    # Retriever
    parser.add_argument('--retriever_result_file',
                        type=str,
                        default="result_file/retriever_result",
                        help='file of retriever result')

    # Rerank
    parser.add_argument('--rerank_batch_size', type=int, default=32,
                        help="rerank batchsize for evaluating")
    parser.add_argument('--rerank_feature_file',
                        type=str,
                        default="dataset/rerank/cached_features_from_0_to_59209_albert_512_64.pkl.gz",
                        help='file of rerank feature')
    parser.add_argument('--rerank_example_file',
                        type=str,
                        default="dataset/rerank/cached_examples_from_0_to_59209_albert_512_64.pkl.gz",
                        help='file of rerank example')
    parser.add_argument('--rerank_result_file',
                        type=str,
                        default="result_file/rerank_result.json",
                        help='file of rerank result')
    parser.add_argument('--rerank_encoder_ck_file',
                        type=str,
                        default="checkpoint/rerank/rerank_albert_12.ckpt",
                        help='checkpoint of rerank albert-xxlarge')
    parser.add_argument('--rerank_downstream_ck_file',
                        type=str,
                        default="checkpoint/rerank/rerank_downstream.ckpt",
                        help='checkpoint of rerank downstream')

    # Reader
    parser.add_argument('--reader_batch_size', type=int, default=32,
                        help="reader batchsize for evaluating")
    parser.add_argument('--reader_feature_file',
                        type=str,
                        default="dataset/reader/cached_features_from_0_to_59209_albert_512_64.pkl.gz",
                        help='file of reader feature')
    parser.add_argument('--reader_example_file',
                        type=str,
                        default="dataset/reader/cached_examples_from_0_to_59209_albert_512_64.pkl.gz",
                        help='file of reader example')
    parser.add_argument('--reader_encoder_ck_file',
                        type=str,
                        default="checkpoint/reader/albert_12_layer.ckpt",
                        help='checkpoint of reader albert-xxlarge')
    parser.add_argument('--reader_downstream_ck_file',
                        type=str,
                        default="checkpoint/reader/reader_downstream.ckpt",
                        help='checkpoint of reader downstream')
    parser.add_argument('--reader_result_file',
                        type=str,
                        default="result_file/reader_result_file.json",
                        help='file of reader result')
    parser.add_argument('--sp_threshold', type=float, default=0.65,
                        help="threshold for selecting supporting sentences")
    parser.add_argument("--max_para_num", default=2, type=int)
    parser.add_argument("--max_sent_num", default=40, type=int)

    return parser


def select_reader_dev_data(args):
    """select reader dev data from result of retriever based on result of reranker"""
    rerank_result_file = args.rerank_result_file
    rerank_feature_file = args.rerank_feature_file
    rerank_example_file = args.rerank_example_file
    reader_feature_file = args.reader_feature_file
    reader_example_file = args.reader_example_file

    with gzip.open(rerank_example_file, "rb") as f:
        dev_examples = pickle.load(f)
    with gzip.open(rerank_feature_file, "rb") as f:
        dev_features = pickle.load(f)
    with open(rerank_result_file, "r") as f:
        rerank_result = json.load(f)

    new_dev_examples = []
    new_dev_features = []

    rerank_unique_ids = defaultdict(int)
    feature_unique_ids = defaultdict(int)

    for qas_id, res in tqdm(rerank_result.items(), desc="get rerank unique ids"):
        rerank_unique_ids[res[0]] = True
    print(f"rerank result num is {len(rerank_unique_ids)}")

    cnt = 0
    for feature in tqdm(dev_features, desc="select rerank top1 feature"):
        if feature.unique_id in rerank_unique_ids:
            feature_unique_ids[feature.unique_id] = True
            if feature.ans_type == 0:
                cnt += 1
            new_dev_features.append(feature)
    print("invalid ans type num: {}".format(cnt))
    print(f"new feature num is {len(new_dev_features)}")

    for example in tqdm(dev_examples, desc="select rerank top1 example"):
        if example.unique_id in rerank_unique_ids and example.unique_id in feature_unique_ids:
            new_dev_examples.append(example)
    print(f"new examples num is {len(new_dev_examples)}")

    assert len(new_dev_examples) == len(new_dev_features)

    print("start save new examples ......")
    with gzip.open(reader_example_file, "wb") as f:
        pickle.dump(new_dev_examples, f)

    print("start save new features ......")
    with gzip.open(reader_feature_file, "wb") as f:
        pickle.dump(new_dev_features, f)
    print("finish selecting reader data !!!")


def get_final_text(pred_text, orig_text, do_lower_case, verbose_logging=False):
    """Project the tokenized prediction back to the original text."""
    def _strip_spaces(text):
        ns_chars = []
        ns_to_s_map = collections.OrderedDict()
        for (i, c) in enumerate(text):
            if c == " ":
                continue
            ns_to_s_map[len(ns_chars)] = i
            ns_chars.append(c)
        ns_text = "".join(ns_chars)
        return (ns_text, ns_to_s_map)

    tokenizer = BasicTokenizer(do_lower_case=do_lower_case)

    tok_text = " ".join(tokenizer.tokenize(orig_text))

    start_position = tok_text.find(pred_text)
    if start_position == -1:
        if verbose_logging:
            print("Unable to find text: '%s' in '%s'" % (pred_text, orig_text))
        return orig_text
    end_position = start_position + len(pred_text) - 1

    (orig_ns_text, orig_ns_to_s_map) = _strip_spaces(orig_text)
    (tok_ns_text, tok_ns_to_s_map) = _strip_spaces(tok_text)

    if len(orig_ns_text) != len(tok_ns_text):
        if verbose_logging:
            logger.info("Length not equal after stripping spaces: '%s' vs '%s'",
                        orig_ns_text, tok_ns_text)
        return orig_text

    # We then project the characters in `pred_text` back to `orig_text` using
    # the character-to-character alignment.
    tok_s_to_ns_map = {}
    for (i, tok_index) in tok_ns_to_s_map.items():
        tok_s_to_ns_map[tok_index] = i

    orig_start_position = None
    if start_position in tok_s_to_ns_map:
        ns_start_position = tok_s_to_ns_map[start_position]
        if ns_start_position in orig_ns_to_s_map:
            orig_start_position = orig_ns_to_s_map[ns_start_position]

    if orig_start_position is None:
        if verbose_logging:
            print("Couldn't map start position")
        return orig_text

    orig_end_position = None
    if end_position in tok_s_to_ns_map:
        ns_end_position = tok_s_to_ns_map[end_position]
        if ns_end_position in orig_ns_to_s_map:
            orig_end_position = orig_ns_to_s_map[ns_end_position]

    if orig_end_position is None:
        if verbose_logging:
            print("Couldn't map end position")
        return orig_text

    output_text = orig_text[orig_start_position:(orig_end_position + 1)]
    return output_text


def get_ans_from_pos(tokenizer, examples, features, y1, y2, unique_id):
    """get answer text from predicted position"""
    feature = features[unique_id]
    example = examples[unique_id]
    tok_to_orig_map = feature.token_to_orig_map
    orig_all_tokens = example.question_tokens + example.doc_tokens

    final_text = " "
    if y1 < len(tok_to_orig_map) and y2 < len(tok_to_orig_map):
        orig_tok_start = tok_to_orig_map[y1]
        orig_tok_end = tok_to_orig_map[y2]
        # -----------------orig all tokens-----------------------------------
        orig_tokens = orig_all_tokens[orig_tok_start: (orig_tok_end + 1)]
        tok_tokens = feature.doc_tokens[y1: y2 + 1]
        tok_text = tokenizer.convert_tokens_to_string(tok_tokens)
        # Clean whitespace
        tok_text = tok_text.strip()
        tok_text = " ".join(tok_text.split())
        orig_text = " ".join(orig_tokens)
        final_text = get_final_text(tok_text, orig_text, True, False)
    # print("final_text: " + final_text)
    return final_text


def convert_to_tokens(examples, features, ids, y1, y2, q_type_prob, tokenizer, sent, sent_names,
                      unique_ids):
    """get raw answer text and supporting sentences"""
    answer_dict = defaultdict(list)

    q_type = np.argmax(q_type_prob, 1)

    for i, qid in enumerate(ids):
        unique_id = unique_ids[i]

        if q_type[i] == 0:
            answer_text = 'yes'
        elif q_type[i] == 1:
            answer_text = 'no'
        elif q_type[i] == 2:
            answer_text = get_ans_from_pos(tokenizer, examples, features, y1[i], y2[i], unique_id)
        else:
            raise ValueError("question type error")

        answer_dict[qid].append(answer_text)
        answer_dict[qid].append(sent[i])
        answer_dict[qid].append(sent_names[i])

    return answer_dict


def normalize_title(text):
    """Resolve different type of unicode encodings / capitarization in HotpotQA data."""
    text = unicodedata.normalize('NFD', text)
    return text[0].capitalize() + text[1:]


def make_wiki_id(title, para_index):
    """make wiki id"""
    title_id = "{0}_{1}".format(normalize_title(title), para_index)
    return title_id


def cal_reranker_metrics(dev_gold_file, rerank_result_file):
    """function for calculating reranker's metrics"""
    with open(dev_gold_file, 'rb') as f:
        gt = json.load(f)
    with open(rerank_result_file, 'rb') as f:
        rerank_result = json.load(f)

    error_ids = []
    cnt = 0
    all = len(gt)

    cnt_c = 0
    cnt_b = 0
    all_c = 0
    all_b = 0

    for item in tqdm(gt, desc="get com and bridge "):
        q_type = item["type"]
        if q_type == "comparison":
            all_c += 1
        elif q_type == "bridge":
            all_b += 1
        else:
            print(f"{q_type} is a error question type!!!")

    for item in tqdm(gt, desc="cal pem"):
        try:
            id = item["_id"]
            pred = rerank_result[id][1]
            sps = item["supporting_facts"]
            q_type = item["type"]

            gold = []
            for t in sps:
                gold.append(normalize_title(t[0]))
            gold = set(gold)

            flag = True
            for t in gold:
                if t not in pred:
                    flag = False
                    break

            if flag == True:
                cnt += 1
            if flag == True:
                if q_type == "comparison":
                    cnt_c += 1
                elif q_type == "bridge":
                    cnt_b += 1
                else:
                    print(f"{q_type} is a error question type!!!")
        except:
            error_ids.append(id)

    with open("error_ids.json", 'w') as f:
        json.dump(error_ids, f)

    print("error id num: {}".format(len(error_ids)))

    return cnt/all, cnt_c/all_c, cnt_b/all_b

