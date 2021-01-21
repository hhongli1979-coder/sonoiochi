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
Data operations, will be used in train.py and eval.py
"""
import os
from pathlib import Path
import numpy as np
import gensim
from mindspore.common import dtype as mstype
import mindspore.dataset as ds
from mindspore import Tensor

__all__ = ["SST5"]


class Generator():
    def __init__(self, input_list):
        self.input_list = input_list

    def __getitem__(self, item):
        return (np.array(self.input_list[item][0], dtype=np.int32), np.array(self.input_list[item][1], dtype=np.int32))

    def __len__(self):
        return len(self.input_list)

class SST5:
    '''
    preprocess SST5 dataset
    '''
    def __init__(self, root_dir, max_length, word2vector_path, embed_pretrained):
        '''
        input:
            root_dir: the root directory path of the MR dataset
            max_length: set the max length of the sentence
            word2vector_path: the path of the word2vector file
            embed_pretrained: whether to use the pretrained embeddings
        '''
        self.path = root_dir
        self.files = []
        mypath = Path(self.path)

        # check whether the input path exits or not
        # check whether the input path is a directory or not
        if not mypath.exists() or not mypath.is_dir():
            print("please check the root dir!")
            raise ValueError

        # walk through the root dir
        print("==now try to get the filename!==")
        for root, _, filename in os.walk(self.path):
            for each in filename:
                self.files.append(os.path.join(root, each))
            break

        # check whether get three files
        if len(self.files) == 3:
            print("successfully get filename!")
            print("==END==")
        else:
            print("There are {} files in the root dir".format(len(self.files)))
            raise ValueError

        # begin to read word vectors and data
        self.word_num = 0
        self.min_length = float("inf")
        self.max_length = float("-inf")
        self.train = []
        self.dev = []
        self.test = []
        self.word2vector = gensim.models.KeyedVectors.load_word2vec_format(word2vector_path, binary=False,
                                                                           encoding='utf-8')
        self.words = self.word2vector.vocab.keys()
        for filename in self.files:
            self.read_data(filename, embed_pretrained)

        self.text2vec(max_length=max_length)

    def get_embed_table(self):
        '''
        get pre-trained glove embeddings
        '''
        embed_table = list()
        count = 0
        embed_size = self.word2vector.vector_size
        embeddings = np.zeros((len(self.vocab), embed_size)).astype(np.float32)
        unk_embedding = 0.01 * (np.random.random((embed_size)) * 2 - np.ones(embed_size)).astype(np.float32)
        for word, idx in self.vocab.items():
            try:
                embeddings[idx, :] = self.word2vector.word_vec(word)
                embed_table.append(self.word2vector.word_vec(word).astype(np.float32))
            # word does not exit in the vocab of glove
            except KeyError:
                count += 1
                embed_table.append(unk_embedding)
                continue
        print("This number of words are not in the vocab: ", count)
        embed_table = Tensor(embed_table, dtype=mstype.float32)
        return embed_table

    def read_data(self, file_path, embed_pretrained):
        '''
        read text into memory

        input:
            file_path: the path where the data is stored in
            embed_pretrained: whether to use pretrained word2vec embeddings
        '''
        with open(file_path, 'r', encoding='utf-8') as f:
            for sentence in f.readlines():
                if embed_pretrained:
                    sentence = sentence.replace('\n', '') \
                        .replace('*', ' ') \
                        .replace('/', ' or ') \
                        .replace(r'\/', ' or ') \
                        .replace('\\', ' ') \
                        .replace('-lrb-', '(') \
                        .replace('-rrb-', ')') \
                        .replace('-', ' ') \
                        .lower()
                    split_result = sentence.split(' ', 1)
                    sentence = split_result[1].split()
                    label = int(split_result[0])
                    sentence = list(filter(lambda x: x, sentence))
                else:
                    split_result = sentence.split(' ', 1)
                    sentence = split_result[1].replace('\n', '') \
                        .replace('"', '') \
                        .replace('\'', '') \
                        .replace('.', '') \
                        .replace(',', '') \
                        .replace('[', '') \
                        .replace(']', '') \
                        .replace('(', '') \
                        .replace(')', '') \
                        .replace(':', '') \
                        .replace('--', '') \
                        .replace('-', ' ') \
                        .replace('\\', '') \
                        .replace('0', '') \
                        .replace('1', '') \
                        .replace('2', '') \
                        .replace('3', '') \
                        .replace('4', '') \
                        .replace('5', '') \
                        .replace('6', '') \
                        .replace('7', '') \
                        .replace('8', '') \
                        .replace('9', '') \
                        .replace('`', '') \
                        .replace('=', '') \
                        .replace('$', '') \
                        .replace('/', '') \
                        .replace('*', '') \
                        .replace(';', '') \
                        .replace('<b>', '') \
                        .replace('%', '')
                    sentence = sentence.split()
                    label = int(split_result[0])
                    sentence = list(filter(lambda x: x, sentence))
                if sentence:
                    self.word_num += len(sentence)
                    self.max_length = self.max_length if self.max_length >= len(sentence) else len(sentence)
                    self.min_length = self.min_length if self.min_length <= len(sentence) else len(sentence)
                    if 'train' in file_path:
                        self.train.append([sentence, label])
                    elif 'dev' in file_path:
                        self.dev.append([sentence, label])
                    elif 'test' in file_path:
                        self.test.append([sentence, label])

    def text2vec(self, max_length):
        '''
        convert the sentence into a vector in an int type

        input:
            max_length: max length of the sentence
        '''
        # vocab = {word : index}
        self.vocab = dict()
        self.vocab['<pad>'] = 0

        for sentence_label in self.train + self.dev + self.test:
            sentence_vector = [0] * max_length
            for index, word in enumerate(sentence_label[0]):
                if index >= max_length:
                    break
                if word not in self.vocab.keys():
                    self.vocab[word] = len(self.vocab)
                    sentence_vector[index] = len(self.vocab) - 1
                else:
                    sentence_vector[index] = self.vocab[word]
            sentence_label[0] = sentence_vector
        self.do_convert = True

    def get_dict_size(self):
        '''
        get number of different words in the whole dataset
        '''
        if self.do_convert:
            return len(self.vocab)
        print("Haven't finished text2vec")
        return -1

    def get_data_info(self):
        '''
        print the dataset info
        '''
        print("==Raw Data info==")
        print("Train Sentences num:", len(self.train))
        print("Dev Sentences num:", len(self.dev))
        print("Test Sentences num:", len(self.test))
        print("The Max sentence length:", self.max_length)
        print("The Min sentence length:", self.min_length)
        print("The Word Num:", self.word_num)
        print("==END==")


    def get_data_example(self, index):
        '''
        to get the index-th data item in the dataset. Just for debug!
        input:
            index: the index of data item.
        '''
        for wordid in self.train[index][0]:
            print([word for word in self.vocab if self.vocab[word] == wordid])
        return self.train[index]

    def create_train_dataset(self, epoch_size, batch_size):
        dataset = ds.GeneratorDataset(source=Generator(input_list=self.train),
                                      column_names=["data", "label"], shuffle=True)
        dataset = dataset.batch(batch_size=batch_size, drop_remainder=True)
        dataset = dataset.repeat(epoch_size)
        return dataset

    def create_dev_dataset(self, batch_size):
        dataset = ds.GeneratorDataset(source=Generator(input_list=self.dev),
                                      column_names=["data", "label"], shuffle=False)
        dataset = dataset.batch(batch_size=batch_size, drop_remainder=True)
        return dataset

    def create_test_dataset(self, batch_size):
        dataset = ds.GeneratorDataset(source=Generator(input_list=self.test),
                                      column_names=["data", "label"], shuffle=False)
        dataset = dataset.batch(batch_size=batch_size, drop_remainder=True)
        return dataset

    def get_dataset(self, batch_size, epoch_size=1):
        return self.create_train_dataset(epoch_size=epoch_size, batch_size=batch_size), \
self.create_dev_dataset(batch_size=batch_size), \
self.create_test_dataset(batch_size=batch_size)
