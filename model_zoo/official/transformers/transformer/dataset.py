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
        for i in range(len(data['data'])):
            paragraphs = data['data'][i]['paragraphs']
            for j in range(len(paragraphs)):
                para = paragraphs[j]['context']
                text.append(para)
        return text

    def get_dataset(self):

        data = self.read_data()
        self.tokenizer.build_vocab(data)
        print('Vocab size:{}'.format(len(self.tokenizer.vocab)))

        def generator():
            for sentence in data:
                # step1: pad and filter
                words = self.tokenizer.tokenize(sentence)
                if len(sentence) > self.seq_length + 1:
                    ids = self.tokenizer.convert_token_to_ids(words)
                    yield (ids[:-1], ids[1:])

        dataset = ds.GeneratorDataset(generator, column_names=['input_ids', 'labels'])
        return dataset
