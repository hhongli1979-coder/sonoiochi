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
import os
import pickle
import time
import argparse
from datetime import timedelta

import numpy as np
from mindspore import dataset as ds

# 词表长度限制(主要控制中文单字的大小）
MAX_VOCAB_SIZE = 10000
# 定义填充未知词和补全词
UNK, PAD = '<UNK>', '<PAD>'


def build_vocab(file_path, tokenizer, max_size, min_freq):
    """
    构造词汇表
    :param file_path:
    :param tokenizer: 分割方式
    :param max_size:
    :param min_freq:
    :return:
    """
    vocab_dict = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Tab为分隔符
            content = line.split('\t')[0]
            for word in tokenizer(content):
                vocab_dict[word] = vocab_dict.get(word, 0) + 1

        vocab_list = sorted(
            [item for item in vocab_dict.items() if item[1] >= min_freq],
            key=lambda x: x[1], reverse=True)[:max_size]

        vocab_dict = {
            word_count[0]: idx for idx, word_count in enumerate(vocab_list)
        }
        vocab_dict.update({
            UNK: len(vocab_dict),
            PAD: len(vocab_dict) + 1
        })

    return vocab_dict


def get_vocab(config, tokenizer):
    if os.path.exists(config.vocab_path):
        vocab = pickle.load(open(config.vocab_path, 'rb'))
    else:
        vocab = build_vocab(config.train_path, tokenizer=tokenizer,
                            max_size=MAX_VOCAB_SIZE, min_freq=1)
        pickle.dump(vocab, open(config.vocab_path, 'wb'))
    print(f'Vocab size: {len(vocab)}')
    return vocab


def get_tokenizer(use_word):
    if use_word:
        tokenizer = lambda x: x.split(' ')
    else:
        tokenizer = lambda x: [y for y in x]

    return tokenizer


def build_dataset(config, use_word=False):
    """
    构造数据集
    :param config:
    :param use_word: 决定是否依据词还是字符进行分词
    :return:
    """
    tokenizer = get_tokenizer(use_word)
    vocab = get_vocab(config, tokenizer)

    def _to_categorical(y, class_num):
        out = [0] * class_num
        out[y] = 1
        return out

    # review: 最大深度有问题,需要拆分函数
    def load_dataset(path, pad_size=32):
        contents = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    content, label = line.split('\t')
                except Exception:
                    continue
                words_line = []
                token = tokenizer(content)
                if pad_size:
                    if len(token) < pad_size:
                        token.extend([PAD] * (pad_size - len(token)))
                    else:
                        token = token[:pad_size]

                # word to id
                for word in token:
                    words_line.append(vocab.get(word, vocab.get(UNK)))
                contents.append((words_line,
                                 _to_categorical(int(label),
                                                 config.num_classes)))
        return contents

    train = load_dataset(config.train_path, config.pad_size)
    test = load_dataset(config.test_path, config.pad_size)
    return vocab, train, test


class IterDatasetGenerator(object):
    def __init__(self, datas):
        self.__index = 0
        self.__data = datas

    def __next__(self):
        if self.__index >= len(self.__data):
            raise StopIteration

        x, y = self.__data[self.__index][0], self.__data[self.__index][1]
        self.__index += 1
        x = np.array(x).astype(np.int32)
        y = np.array(y).astype(np.float32)
        return (x, y)

    def __iter__(self):
        self.__index = 0
        return self

    def __len__(self):
        return len(self.__data)


def build_iterator(dataset, batch_size):
    generator = IterDatasetGenerator(dataset)
    data_iter = ds.GeneratorDataset(generator, ['data', 'label'],
                                    shuffle=False)
    data_iter = data_iter.batch(batch_size)
    return data_iter


def get_time_dif(start_time):
    """获取已使用时间"""
    end_time = time.time()
    time_dif = end_time - start_time

    return timedelta(seconds=int(round(time_dif)))


def load_data(config):
    start = time.time()
    vocab, train_data, test_data = build_dataset(config, use_word=True)

    train_iter = build_iterator(train_data, config.batch_size)
    test_iter = build_iterator(test_data, config.batch_size)
    print('Time usage:{}s'.format(get_time_dif(start)))

    return vocab, train_iter, test_iter


def get_args():
    parser = argparse.ArgumentParser(description='TextRCNN')
    parser.add_argument('--dataset_path', default=False, type=str, help='请输入数据集地址')
    args = parser.parse_args()
    return args.dataset_path
