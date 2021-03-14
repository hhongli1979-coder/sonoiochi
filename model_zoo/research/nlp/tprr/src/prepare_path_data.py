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
"""generate reranker data from retriever result"""
import pickle
import gzip
from tqdm import tqdm

from src.data_utils import read_json, make_wiki_id, convert_text_to_tokens, normalize_title, whitespace_tokenize
from src.doc_db import DocDB
from src.build_rerank_data import read_hotpot_examples, convert_example_to_features

from transformers import AutoTokenizer


def judge(path, path_set, reverse=False, golds=None, mode='or'):
    """judge function"""
    if path[0] == path[-1]:
        return False
    if path in path_set:
        return False
    if reverse and path[::-1] in path_set:
        return False
    if not golds:
        return True
    if mode == 'or':
        return any(gold not in path for gold in golds)
    if mode == 'and':
        return all(gold not in path for gold in golds)
    return False


def get_context_and_sents(path, doc_db):
    """get context ans sentences"""
    context = {}
    sents = {}
    for title in path:
        para_info = doc_db.get_doc_info(title)
        if title.endswith('_0'):
            title = title[:-2]
        context[title] = pickle.loads(para_info[1])
        sents[title] = pickle.loads(para_info[2])
    return context, sents


def gen_dev_data(dev_file, db_path, topk_file):
    """generate dev data"""
    # ----------------------------------------db info-----------------------------------------------
    topk_data = read_json(topk_file)  # path
    doc_db = DocDB(db_path)  # db get offset
    print('load db successfully!')

    # ---------------------------------------------supervision ------------------------------------------
    dev_data = read_json(dev_file)
    qid2sp = {}
    qid2ans = {}
    qid2type = {}
    qid2path = {}
    for _, data in enumerate(dev_data):
        sp_facts = data['supporting_facts'] if 'supporting_facts' in data else None
        qid2sp[data['_id']] = sp_facts
        qid2ans[data['_id']] = data['answer'] if 'answer' in data else None
        qid2type[data['_id']] = data['type'] if 'type' in data else None
        qid2path[data['_id']] = list(set(list(zip(*sp_facts))[0])) if sp_facts else None

    new_dev_data = []

    for q_idx, data in enumerate(tqdm(topk_data)):
        qid = data['q_id']
        question = data['question']
        topk_titles = data['topk_titles']
        gold_path = list(map(lambda x: normalize_title(x), qid2path[qid])) if qid2path[qid] else None

        all_titles = []
        for titles in topk_titles:
            titles = list(map(lambda x: normalize_title(x), titles))
            if len(titles) == 1:
                continue
            path = titles[:2]
            if judge(path, all_titles):
                all_titles.append(titles[:2])
            if len(titles) == 3:
                path = titles[1:]
                if judge(path, all_titles):
                    all_titles.append(titles[1:])

        # --------------------------------------------------process query-----------------------------------

        question = " ".join(whitespace_tokenize(question))
        question = question.strip()
        q_tokens, q_char_to_word_offset = convert_text_to_tokens(question)

        gold_path = list(map(lambda x: make_wiki_id(x, 0), gold_path)) if gold_path else None
        for path in all_titles:
            context, sents = get_context_and_sents(path, doc_db)
            ans_label = int(gold_path[0] in path and gold_path[1] in path) if gold_path else None

            new_dev_data.append({
                'qid': qid,
                'type': qid2type[qid],
                'question': question,
                'q_tokens': q_tokens,
                'context': context,
                'sents': sents,
                'answer': qid2ans[qid],
                'sp': qid2sp[qid],
                'ans_para': None,
                'is_impossible': False if ans_label == 1 else True
            })

    return new_dev_data


def get_rerank_data(args):
    """function for generating reranker's data"""
    new_dev_data = gen_dev_data(dev_file=args.dev_gold_file,
                                db_path=args.wiki_db_file,
                                topk_file=args.retriever_result_file)
    tokenizer = AutoTokenizer.from_pretrained(args.albert_model_path)
    new_tokens = ['[q]', '[/q]', '<t>', '</t>', '[s]']
    tokenizer.add_tokens(new_tokens)

    examples = read_hotpot_examples(new_dev_data)
    features = convert_example_to_features(tokenizer=tokenizer, args=args, examples=examples)

    with gzip.open(args.rerank_example_file, "wb") as f:
        pickle.dump(examples, f)
    with gzip.open(args.rerank_feature_file, "wb") as f:
        pickle.dump(features, f)
