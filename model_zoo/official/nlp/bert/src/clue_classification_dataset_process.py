# Copyright 2020 Huawei Technologies Co., Ltd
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

"""
sample script of processing CLUE classification dataset using mindspore.dataset.text for fine-tuning bert
"""

import os
import json
import argparse
import numpy as np

import mindspore.common.dtype as mstype
import mindspore.dataset as ds
import mindspore.dataset.text as text
import mindspore.dataset.transforms.c_transforms as ops


def process_label(content):
    """process cluener2020 labels"""
    len_ = len(content["text"])
    labels = ["O"] * len_
    for k, v in content["label"].items():
        for _, vv in v.items():
            for vvv in vv:
                span = vvv
                s = span[0]
                e = span[1] + 1
                if e - s == 1:
                    labels[s] = "S_" + k
                else:
                    labels[s] = "B_" + k
                    for i in range(s + 1, e - 1):
                        labels[i] = "M_" + k
                    labels[e - 1] = "E_" + k
    return labels


def process_cluener2020(data_file, data_usage='train'):
    """process cluener2020"""
    if data_usage == 'test':
        for line in open(data_file):
            if not line.strip():
                continue
            content = json.loads(line.strip())
            len_ = len(content["text"])
            labels = [0] * len_
            yield (np.array(content["text"]), np.array(labels))
    else:
        for line in open(data_file):
            if not line.strip():
                continue
            content = json.loads(line.strip())
            labels = process_label(content)
            yield (np.array(content["text"]), np.array(list(labels)))


def process_cluener2020_clue_dataset(data_dir, label_list, bert_vocab_path, data_usage='train', shuffle_dataset=False,
                                     max_seq_len=128, batch_size=16):
    """
    Process CLUENER2020 dataset:
        data_dir = ...
        label2id = json.loads(open("label2id.json").read())
        label_list = list(label2id.keys())
        bert_vocab_path = "vocab_ch.txt"
        ds = process_cluener2020_clue_dataset(data_dir, label_list, bert_vocab_path, data_usage='train')
        ds.save("ner.mindrecord")
    """
    ### Loading CLUENER2020 from CLUEDataset
    assert data_usage in ['train', 'eval', 'test']
    if data_usage == 'train':
        dataset = ds.GeneratorDataset(process_cluener2020(os.path.join(data_dir, "train.json"), data_usage=data_usage),
                                      column_names=['text', 'label'], shuffle=shuffle_dataset)
    elif data_usage == 'eval':
        dataset = ds.GeneratorDataset(process_cluener2020(os.path.join(data_dir, "dev.json"), data_usage=data_usage),
                                      column_names=['text', 'label'], shuffle=shuffle_dataset)
    else:
        dataset = ds.GeneratorDataset(process_cluener2020(os.path.join(data_dir, "test.json"), data_usage=data_usage),
                                      column_names=['text', 'label'], shuffle=shuffle_dataset)
    ### Processing label
    if data_usage == 'test':
        dataset = dataset.map(operations=ops.Slice(slice(0, max_seq_len)), input_columns=["label"])
        dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0),
                              input_columns=["label"], output_columns=["label_ids"])
    else:
        label_vocab = text.Vocab.from_list(label_list)
        label_lookup = text.Lookup(label_vocab)
        dataset = dataset.map(operations=label_lookup, input_columns="label", output_columns="label_ids")
        dataset = dataset.map(operations=ops.Concatenate(prepend=np.array([0], dtype='i')),
                              input_columns=["label_ids"])
        dataset = dataset.map(operations=ops.Slice(slice(0, max_seq_len)), input_columns=["label_ids"])
        dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["label_ids"])
    ### Processing sentence
    vocab = text.Vocab.from_file(bert_vocab_path)
    lookup = text.Lookup(vocab, unknown_token='[UNK]')
    unicode_char_tokenizer = text.UnicodeCharTokenizer()
    dataset = dataset.map(operations=unicode_char_tokenizer, input_columns=["text"], output_columns=["sentence"])
    dataset = dataset.map(operations=ops.Slice(slice(0, max_seq_len-2)), input_columns=["sentence"])
    dataset = dataset.map(operations=ops.Concatenate(prepend=np.array(["[CLS]"], dtype='S'),
                                                     append=np.array(["[SEP]"], dtype='S')), input_columns=["sentence"])
    dataset = dataset.map(operations=lookup, input_columns=["sentence"], output_columns=["input_ids"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["input_ids"])
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["input_ids"],
                          output_columns=["input_ids", "input_mask"],
                          column_order=["input_ids", "input_mask", "label_ids"])
    dataset = dataset.map(operations=ops.Mask(ops.Relational.NE, 0, mstype.int32), input_columns=["input_mask"])
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["input_ids"],
                          output_columns=["input_ids", "segment_ids"],
                          column_order=["input_ids", "input_mask", "segment_ids", "label_ids"])
    dataset = dataset.map(operations=ops.Fill(0), input_columns=["segment_ids"])
    dataset = dataset.batch(batch_size, drop_remainder=True)
    return dataset



def process_tnews_clue_dataset(data_dir, label_list, bert_vocab_path, data_usage='train', shuffle_dataset=False,
                               max_seq_len=128, batch_size=64, drop_remainder=True):
    """
    Process TNEWS dataset
    Usage:
        ds = process_tnews_clue_dataset(data_dir, ["100", "101", "102", "103", "104", "106", "107", "108", "109",
                                        "110", "112", "113", "114", "115", "116"], bert_vocab_path,
                                        data_usage='train', shuffle_dataset=False, max_seq_len=128,
                                        batch_size=64, drop_remainder=True)
        ds.save(tnews.mindrecord)
    """
    ### Loading TNEWS from CLUEDataset
    assert data_usage in ['train', 'eval', 'test']
    if data_usage == 'train':
        dataset = ds.CLUEDataset(os.path.join(data_dir, "train.json"), task='TNEWS',
                                 usage=data_usage, shuffle=shuffle_dataset)
    elif data_usage == 'eval':
        dataset = ds.CLUEDataset(os.path.join(data_dir, "dev.json"), task='TNEWS',
                                 usage=data_usage, shuffle=shuffle_dataset)
    else:
        dataset = ds.CLUEDataset(os.path.join(data_dir, "test.json"), task='TNEWS',
                                 usage=data_usage, shuffle=shuffle_dataset)
    ### Processing label
    if data_usage == 'test':
        dataset = dataset.map(operations=ops.Duplicate(), input_columns=["id"], output_columns=["id", "label_ids"],
                              column_order=["id", "label_ids", "sentence"])
        dataset = dataset.map(operations=ops.Fill(0), input_columns=["label_ids"])
    else:
        label_vocab = text.Vocab.from_list(label_list)
        label_lookup = text.Lookup(label_vocab)
        dataset = dataset.map(operations=label_lookup, input_columns="label", output_columns="label_ids")
    ### Processing sentence
    vocab = text.Vocab.from_file(bert_vocab_path)
    tokenizer = text.BertTokenizer(vocab, lower_case=True)
    lookup = text.Lookup(vocab, unknown_token='[UNK]')
    dataset = dataset.map(operations=tokenizer, input_columns=["sentence"])
    dataset = dataset.map(operations=ops.Slice(slice(0, max_seq_len-2)), input_columns=["sentence"])
    dataset = dataset.map(operations=ops.Concatenate(prepend=np.array(["[CLS]"], dtype='S'),
                                                     append=np.array(["[SEP]"], dtype='S')), input_columns=["sentence"])
    dataset = dataset.map(operations=lookup, input_columns=["sentence"], output_columns=["input_ids"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["input_ids"])
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["input_ids"],
                          output_columns=["input_ids", "input_mask"],
                          column_order=["input_ids", "input_mask", "label_ids"])
    dataset = dataset.map(operations=ops.Mask(ops.Relational.NE, 0, mstype.int32), input_columns=["input_mask"])
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["input_ids"],
                          output_columns=["input_ids", "segment_ids"],
                          column_order=["input_ids", "input_mask", "segment_ids", "label_ids"])
    dataset = dataset.map(operations=ops.Fill(0), input_columns=["segment_ids"])
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    return dataset


def process_cmnli_clue_dataset(data_dir, label_list, bert_vocab_path, data_usage='train', shuffle_dataset=False,
                               max_seq_len=128, batch_size=64, drop_remainder=True):
    """Process CMNLI dataset"""
    ### Loading CMNLI from CLUEDataset
    assert data_usage in ['train', 'eval', 'test']
    if data_usage == 'train':
        dataset = ds.CLUEDataset(os.path.join(data_dir, "train.json"), task='CMNLI',
                                 usage=data_usage, shuffle=shuffle_dataset)
    elif data_usage == 'eval':
        dataset = ds.CLUEDataset(os.path.join(data_dir, "dev.json"), task='CMNLI',
                                 usage=data_usage, shuffle=shuffle_dataset)
    else:
        dataset = ds.CLUEDataset(os.path.join(data_dir, "test.json"), task='CMNLI',
                                 usage=data_usage, shuffle=shuffle_dataset)
    ### Processing label
    if data_usage == 'test':
        dataset = dataset.map(operations=ops.Duplicate(), input_columns=["id"], output_columns=["id", "label_id"],
                              column_order=["id", "label_id", "sentence1", "sentence2"])
        dataset = dataset.map(operations=ops.Fill(0), input_columns=["label_id"])
    else:
        label_vocab = text.Vocab.from_list(label_list)
        label_lookup = text.Lookup(label_vocab)
        dataset = dataset.map(operations=label_lookup, input_columns="label", output_columns="label_id")
    ### Processing sentence pairs
    vocab = text.Vocab.from_file(bert_vocab_path)
    tokenizer = text.BertTokenizer(vocab, lower_case=True)
    lookup = text.Lookup(vocab, unknown_token='[UNK]')
    ### Tokenizing sentences and truncate sequence pair
    dataset = dataset.map(operations=tokenizer, input_columns=["sentence1"])
    dataset = dataset.map(operations=tokenizer, input_columns=["sentence2"])
    dataset = dataset.map(operations=text.TruncateSequencePair(max_seq_len - 3),
                          input_columns=["sentence1", "sentence2"])
    ### Adding special tokens
    dataset = dataset.map(operations=ops.Concatenate(prepend=np.array(["[CLS]"], dtype='S'),
                                                     append=np.array(["[SEP]"], dtype='S')),
                          input_columns=["sentence1"])
    dataset = dataset.map(operations=ops.Concatenate(append=np.array(["[SEP]"], dtype='S')),
                          input_columns=["sentence2"])
    ### Generating segment_ids
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["sentence1"],
                          output_columns=["sentence1", "type_sentence1"],
                          column_order=["sentence1", "type_sentence1", "sentence2", "label_id"])
    dataset = dataset.map(operations=ops.Duplicate(),
                          input_columns=["sentence2"], output_columns=["sentence2", "type_sentence2"],
                          column_order=["sentence1", "type_sentence1", "sentence2", "type_sentence2", "label_id"])
    dataset = dataset.map(operations=[lookup, ops.Fill(0)], input_columns=["type_sentence1"])
    dataset = dataset.map(operations=[lookup, ops.Fill(1)], input_columns=["type_sentence2"])
    dataset = dataset.map(operations=ops.Concatenate(),
                          input_columns=["type_sentence1", "type_sentence2"], output_columns=["segment_ids"],
                          column_order=["sentence1", "sentence2", "segment_ids", "label_id"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["segment_ids"])
    ### Generating text_ids
    dataset = dataset.map(operations=ops.Concatenate(),
                          input_columns=["sentence1", "sentence2"], output_columns=["text_ids"],
                          column_order=["text_ids", "segment_ids", "label_id"])
    dataset = dataset.map(operations=lookup, input_columns=["text_ids"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["text_ids"])
    ### Generating mask_ids
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["text_ids"],
                          output_columns=["text_ids", "mask_ids"],
                          column_order=["text_ids", "mask_ids", "segment_ids", "label_id"])
    dataset = dataset.map(operations=ops.Mask(ops.Relational.NE, 0, mstype.int32), input_columns=["mask_ids"])
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    return dataset


def cola_generator_func(datafile, data_usage):
    """process cola"""
    import csv
    with open(datafile, "r") as f:
        reader = csv.reader(f, delimiter="\t", quotechar=None)
        if data_usage == "test":
            try:
                next(reader)
            except StopIteration:
                raise Exception("file is empty: ", datafile)
            for line in reader:
                idx = np.array(int(line[0]))
                sentence = np.array([1])
                yield (idx, sentence)
        else:
            for line in reader:
                tag = np.array(line[0])
                label_desc = np.array(line[1])
                star = np.array(line[2])
                sentence = np.array(line[3])
                yield (tag, label_desc, star, sentence)


def process_cola_glue_dataset(data_dir, label_list, bert_vocab_path, data_usage='train', shuffle_dataset=False,
                              max_seq_len=128, batch_size=64, drop_remainder=True):
    """
    Process Cola dataset
    ds = process_cola_glue_dataset(data_dir, ["0", "1"], bert_vocab_path, data_usage='train',
                                   shuffle_dataset=False, max_seq_len=128, batch_size=1, drop_remainder=True)
    ds.save("cola.mindrecord")
    """
    ### Loading CoLA from CSVDataset
    assert data_usage in ['train', 'eval', 'test']
    if data_usage == 'train':
        dataset = ds.GeneratorDataset(source=cola_generator_func(os.path.join(data_dir, "train.tsv"), data_usage),
                                      column_names=['tag', 'label_desc', 'star', 'sentence'], shuffle=shuffle_dataset)
    elif data_usage == 'eval':
        dataset = ds.GeneratorDataset(source=cola_generator_func(os.path.join(data_dir, "dev.tsv"), data_usage),
                                      column_names=['tag', 'label_desc', 'star', 'sentence'], shuffle=shuffle_dataset)
    else:
        dataset = ds.GeneratorDataset(source=cola_generator_func(os.path.join(data_dir, "test.tsv"), data_usage),
                                      column_names=['id', 'sentence'], shuffle=shuffle_dataset)
    ### Processing label
    if data_usage == 'test':
        dataset = dataset.map(operations=ops.Duplicate(), input_columns=["id"], output_columns=["id", "label_ids"],
                              column_order=["id", "label_ids", "sentence"])
        dataset = dataset.map(operations=ops.Fill(0), input_columns=["label_ids"])
    else:
        label_vocab = text.Vocab.from_list(label_list)
        label_lookup = text.Lookup(label_vocab)
        dataset = dataset.map(operations=label_lookup, input_columns="label_desc", output_columns="label_ids")
    ### Processing sentence
    vocab = text.Vocab.from_file(bert_vocab_path)
    tokenizer = text.BertTokenizer(vocab, lower_case=True)
    lookup = text.Lookup(vocab, unknown_token='[UNK]')
    dataset = dataset.map(operations=tokenizer, input_columns=["sentence"])
    dataset = dataset.map(operations=ops.Slice(slice(0, max_seq_len - 2)), input_columns=["sentence"])
    dataset = dataset.map(operations=ops.Concatenate(prepend=np.array(["[CLS]"], dtype='S'),
                                                     append=np.array(["[SEP]"], dtype='S')), input_columns=["sentence"])
    dataset = dataset.map(operations=lookup, input_columns=["sentence"], output_columns=["input_ids"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["input_ids"])
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["input_ids"],
                          output_columns=["input_ids", "input_mask"],
                          column_order=["input_ids", "input_mask", "label_ids"])
    dataset = dataset.map(operations=ops.Mask(ops.Relational.NE, 0, mstype.int32), input_columns=["input_mask"])
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["input_ids"],
                          output_columns=["input_ids", "segment_ids"],
                          column_order=["input_ids", "input_mask", "segment_ids", "label_ids"])
    dataset = dataset.map(operations=ops.Fill(0), input_columns=["segment_ids"])
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    return dataset


def process_mrpc_glue_dataset(data_dir, label_list, bert_vocab_path, data_usage='train', shuffle_dataset=False,
                              max_seq_len=128, batch_size=64, drop_remainder=True):
    """Process Mrpc dataset"""
    ### Loading Mrpc from CSVDataset
    assert data_usage in ['train', 'eval', 'test']
    if data_usage == 'train':
        dataset = ds.GeneratorDataset(source=mrpc_generator_func,
                                      column_names=['label_desc', 'id1', 'id2', 'sentence1', 'sentence2'],
                                      shuffle=shuffle_dataset)
    elif data_usage == 'eval':
        dataset = ds.GeneratorDataset(source=mrpc_generator_func,
                                      column_names=['label_desc', 'id1', 'id2', 'sentence1', 'sentence2'],
                                      shuffle=shuffle_dataset)
    else:
        dataset = ds.GeneratorDataset(source=mrpc_generator_func,
                                      column_names=['label_desc', 'id1', 'id2', 'sentence1', 'sentence2'],
                                      shuffle=shuffle_dataset)
    ### Processing label
    if data_usage == 'test':
        dataset = dataset.map(operations=ops.Duplicate(), input_columns=["id"], output_columns=["id", "label_id"],
                              column_order=["id", "label_id", "sentence1", "sentence2"])
        dataset = dataset.map(operations=ops.Fill(0), input_columns=["label_id"])
    else:
        label_vocab = text.Vocab.from_list(label_list)
        label_lookup = text.Lookup(label_vocab)
        dataset = dataset.map(operations=label_lookup, input_columns="label_desc", output_columns="label_id")
    ### Processing sentence pairs
    vocab = text.Vocab.from_file(bert_vocab_path)
    tokenizer = text.BertTokenizer(vocab, lower_case=True)
    lookup = text.Lookup(vocab, unknown_token='[UNK]')
    ### Tokenizing sentences and truncate sequence pair
    dataset = dataset.map(operations=tokenizer, input_columns=["sentence1"])
    dataset = dataset.map(operations=tokenizer, input_columns=["sentence2"])
    dataset = dataset.map(operations=text.TruncateSequencePair(max_seq_len - 3),
                          input_columns=["sentence1", "sentence2"])
    ### Adding special tokens
    dataset = dataset.map(operations=ops.Concatenate(prepend=np.array(["[CLS]"], dtype='S'),
                                                     append=np.array(["[SEP]"], dtype='S')),
                          input_columns=["sentence1"])
    dataset = dataset.map(operations=ops.Concatenate(append=np.array(["[SEP]"], dtype='S')),
                          input_columns=["sentence2"])
    ### Generating segment_ids
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["sentence1"],
                          output_columns=["sentence1", "type_sentence1"],
                          column_order=["sentence1", "type_sentence1", "sentence2", "label_id"])
    dataset = dataset.map(operations=ops.Duplicate(),
                          input_columns=["sentence2"], output_columns=["sentence2", "type_sentence2"],
                          column_order=["sentence1", "type_sentence1", "sentence2", "type_sentence2", "label_id"])
    dataset = dataset.map(operations=[lookup, ops.Fill(0)], input_columns=["type_sentence1"])
    dataset = dataset.map(operations=[lookup, ops.Fill(1)], input_columns=["type_sentence2"])
    dataset = dataset.map(operations=ops.Concatenate(),
                          input_columns=["type_sentence1", "type_sentence2"], output_columns=["segment_ids"],
                          column_order=["sentence1", "sentence2", "segment_ids", "label_id"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["segment_ids"])
    ### Generating text_ids
    dataset = dataset.map(operations=ops.Concatenate(),
                          input_columns=["sentence1", "sentence2"], output_columns=["text_ids"],
                          column_order=["text_ids", "segment_ids", "label_id"])
    dataset = dataset.map(operations=lookup, input_columns=["text_ids"])
    dataset = dataset.map(operations=ops.PadEnd([max_seq_len], 0), input_columns=["text_ids"])
    ### Generating mask_ids
    dataset = dataset.map(operations=ops.Duplicate(), input_columns=["text_ids"],
                          output_columns=["text_ids", "mask_ids"],
                          column_order=["text_ids", "mask_ids", "segment_ids", "label_id"])
    dataset = dataset.map(operations=ops.Mask(ops.Relational.NE, 0, mstype.int32), input_columns=["mask_ids"])
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    return dataset


def create_cluener2020_ds(data_dir, label2id, bert_vocab_path, data_usage='train', shuffle=True,
                          max_seq_len=128, bs=32):
    label2id = json.loads(open(label2id).read())
    label_list = list(label2id.keys())
    dataset = process_cluener2020_clue_dataset(data_dir, label_list, bert_vocab_path, data_usage=data_usage,
                                               shuffle_dataset=shuffle, max_seq_len=max_seq_len, batch_size=bs)
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="create mindrecord")
    parser.add_argument("--task", type=str, default="cluener2020", choices=["cluener2020"], help="Which dataset")
    parser.add_argument("--data_dir", type=str, default="", help="Save dataset path")
    parser.add_argument("--vocab_file", type=str, default="", help="Vocab file path")
    parser.add_argument("--data_usage", type=str, default="train", choices=["train", "eval", "test"],
                        help="Data usage")
    parser.add_argument("--save_mindrecord", type=bool, default=True, choices=[True, False],
                        help="Whether to save as mindrecord")
    parser.add_argument("--shuffle", type=bool, default=True, choices=[True, False], help="Dataset shuffle")
    parser.add_argument("--max_seq_len", type=int, default=128, help="Sequence length")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--save_path", type=str, default="./my.mindrecord", help="Path to save mindrecord")
    parser.add_argument("--label2id", type=str, default="",
                        help="Label2id file path, must be set for cluener2020 task")
    args_opt = parser.parse_args()
    if args_opt.task == "cluener2020":
        if args_opt.label2id == "":
            raise ValueError("label2id should not be empty")
        ds = create_cluener2020_ds(args_opt.data_dir, args_opt.label2id, args_opt.vocab_file,
                                   args_opt.data_usage, args_opt.shuffle, args_opt.max_seq_len, args_opt.batch_size)
        if args_opt.save_mindrecord:
            ds.save(args_opt.save_path)
