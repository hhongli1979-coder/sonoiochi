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
"""
Create dataset for training and evaluating
"""

import os
import numpy as np
import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.common.dtype as mstype
import json


class ToyDataset():
    def __init__(self, file_path, seq_length, tokenizer):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.seq_length = seq_length

    def read_data(self):
        with open(self.file_path, 'r') as fp:
            data = json.load(fp)
        text = []
        qas = []
        for i in range(len(data['data'])):
            paragraphs = data['data'][i]['paragraphs']
            for j in range(len(paragraphs)):
                para = paragraphs[j]['context']
                text.append(para)
                qas.append(paragraphs[j]['qas'][0]['question'])
        return (text, qas)

    def get_dataset(self):

        text, qas = self.read_data()
        self.tokenizer.build_vocab(text)
        print('Vocab size:{}'.format(len(self.tokenizer.vocab)))

        type_cast_op = C.TypeCast(mstype.int32)
        type_cast_op_float = C.TypeCast(mstype.float16)

        def generator():
            for sentence in text:
                # step1: pad and filter
                words = self.tokenizer.tokenize(sentence)
                if len(words) > self.seq_length + 1:
                    ids = self.tokenizer.convert_token_to_ids(words)
                    ids = ids[:self.seq_length + 1]
                    input_position = np.arange(0, self.seq_length)
                    attention_mask = np.tri(self.seq_length, self.seq_length, 0)
                    yield (np.array(ids), input_position, attention_mask)

        def generator_seq2seq():
            for para, question in zip(text, qas):
                para_words = self.tokenizer.tokenize(para)
                question_words = self.tokenizer.tokenize(question)
                if len(para_words) > self.seq_length + 1:
                    src_seq = self.seq_length[0]
                    para_ids = self.tokenizer.convert_token_to_ids(para_words)
                    para_ids = para_ids[:self.seq_length[0] + 1]
                    input_position = np.arange(0, self.seq_length[0])
                    attention_mask = np.ones((self.seq_length[0], self.seq_length[0]))

                    tgt_seq = self.seq_length[1]
                    if len(question_words) < tgt_seq + 1:
                        question_words += ['PAD'] * (tgt_seq + 1 - len(question_words))
                    else:
                        question_words = question_words[:tgt_seq + 1]

                    question_ids = self.tokenizer.convert_token_to_ids(question_words)
                    question_position = np.arange(0, tgt_seq).astype(np.int32)
                    question_mask = np.tri(tgt_seq, tgt_seq, 0).astype(np.float16)

                    memory_mask = np.ones((src_seq, tgt_seq)).astype(np.float16)

                    yield (np.array(para_ids),
                           input_position,
                           attention_mask,
                           np.array(question_ids),
                           question_position,
                           question_mask,
                           memory_mask),

        if isinstance(self.seq_length, tuple):
            ts = ds.GeneratorDataset(generator_seq2seq, column_names=['input_ids',
                                                                      'input_position',
                                                                      'attention_mask',
                                                                      'question_ids',
                                                                      'question_position',
                                                                      'question_mask',
                                                                      'memory_mask'])
            ts = ts.map(input_columns="input_ids", operations=type_cast_op)
            ts = ts.map(input_columns="input_position", operations=type_cast_op_float)
            ts = ts.map(input_columns="attention_mask", operations=type_cast_op_float)

        else:
            ts = ds.GeneratorDataset(generator, column_names=['input_ids', 'input_position', 'attention_mask'])
            ts = ts.map(input_columns="input_ids", operations=type_cast_op)
            ts = ts.map(input_columns="input_position", operations=type_cast_op_float)
            ts = ts.map(input_columns="attention_mask", operations=type_cast_op_float)
        return ts


class MindRecord():
    def __init__(self, file_path, seq_length):
        self.file_path = file_path
        self.seq_length = seq_length

    def _get_input_data_batch_slice_map(self, input_ids, eod_id, rank, dis, eod_reset):
        """
        Generate position_id and attention_mask according to input_ids considering eod reset

        Inputs:
            input_ids: the input token ids
            eod_id: the id for <EOD>
            rank: the current rank
            dis: the slice value for each rank
            eod_reset: whether to open eod reset or not
        returns:
            input_ids: the input token ids
            position_id: the position ids cosidering eod reset
            attention_mask: the attention mask considering eod reset
        """
        rank = int(rank)
        input_ids = input_ids[rank * dis: (rank + 1) * dis]
        if not eod_reset:
            return input_ids
        seq_length = input_ids.shape[1] - 1
        # Initialize position_ids and attention_mask
        batch_input_ids = input_ids
        batch_position_ids = np.ones((dis, seq_length))
        batch_attention_mask = np.ones((dis, seq_length, seq_length))

        # Loop through batches
        for bs_i, _ in enumerate(range(len(input_ids))):
            # Get normal position_ids and attention_mask
            local_ids = input_ids[bs_i]
            batch_attention_mask[bs_i] = np.tril(np.ones(shape=(seq_length, seq_length)))
            batch_position_ids[bs_i] = np.arange(seq_length)
            # Find eod_of_document
            eod_index = batch_position_ids[bs_i, local_ids[:-1] == eod_id].astype(np.int32)
            prev_index = 0
            for i in range(eod_index.size):
                # Reset position_ids and attention_mask considering EOD
                index = eod_index[i]
                batch_attention_mask[bs_i, (index + 1):, :(index + 1)] = 0
                batch_position_ids[bs_i, (index + 1):] -= (index + 1 - prev_index)
                prev_index = index + 1
        return batch_input_ids, batch_position_ids, batch_attention_mask

    def get_dataset(self, batch_size,
                    device_num=1, rank=0, drop=True, full_batch=False,
                    eod_id=9, column_name='input_ids', epoch=1):
        """
        Create dataset

        Inputs:
            batch_size: batch size
            data_path: path of your MindRecord files
            device_num: total device number
            rank: current rank id
            drop: whether drop remainder
            eod_reset: whether enable position reset and attention mask reset
            eod_id: the id for <EOD>
            column_name: the column name of the mindrecord file. Default is input_ids
            epoch: The repeat times of the dataset
        Returns:
            dataset_restore: the dataset for training or evaluating
        """
        ds.config.set_seed(1)
        # Control the size of data queue in the consideration of the memory
        ds.config.set_prefetch_size(1)

        # Get path for source data files
        home_path = os.path.join(os.getcwd(), self.file_path)
        files = os.listdir(self.file_path)
        data = [
            os.path.join(home_path, name) for name in files
            if not name.endswith(".db")
        ]
        # Ensure the order of mindrecords is same in all machines, otherwise it will meet loss converge problem.
        data.sort()

        # Load data files and preprocess
        dataset = ds.MindDataset(data, columns_list=[column_name], shuffle=False)
        type_cast_op = C.TypeCast(mstype.int32)
        type_cast_op_float = C.TypeCast(mstype.float16)

        if full_batch:
            # no need to slice from the inputs
            rank = 0
            dis = batch_size
        else:
            # Each card slice a small batch from the full batch
            dis = int(batch_size / device_num)
            if batch_size % device_num != 0:
                raise ValueError(
                    f"batch size {batch_size} should be a multiple of device number {device_num}."
                    " You should change the args: per_batch_size.")

        map_func = (lambda input_ids: get_input_data_batch_slice_map(input_ids, eod_id, rank, dis, eod_reset))
        # If eod_reset enabled, another two inputs will be generated through input_ids
        dataset = dataset.batch(batch_size, drop_remainder=drop)
        dataset = dataset.map(operations=map_func, input_columns=[column_name],
                              output_columns=[column_name, "position_id", "attention_mask"],
                              column_order=[column_name, "position_id", "attention_mask"])
        dataset = dataset.map(input_columns="position_id", operations=type_cast_op)
        dataset = dataset.map(input_columns="attention_mask", operations=type_cast_op_float)
        dataset = dataset.map(input_columns=column_name, operations=type_cast_op)
        dataset = dataset.repeat(epoch)
        return dataset
