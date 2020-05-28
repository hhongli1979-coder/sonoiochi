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
"""Tokenizer."""
import os
import argparse

from nltk.tokenize import word_tokenize
from multiprocessing import Pool

parser = argparse.ArgumentParser(description='Corpus tokenizer which text file must end with `.txt`.')
parser.add_argument("--corpus_folder", type=str, default="", required=True,
                    help="Corpus folder path, if multi-folders are provided, use ',' split folders.")
parser.add_argument("--output_folder", type=str, default="", required=True,
                    help="Output folder path.")


def create_vocab(file_path, tokenized_file=None):
    print(f" | Processing {file_path}.")
    tokenized_sen = []
    with open(file_path, "r") as f:
        for sen in f:
            tokens = word_tokenize(sen)
            if len(tokens) > 128:
                continue
            tokenized_sen.append(" ".join(tokens) + "\n")

    print(f" | Writing {file_path}.")
    with open(tokenized_file, "w") as file:
        file.writelines(tokenized_sen)


def tokenize():
    args, _ = parser.parse_known_args()
    src_folder = args.corpus.split(",")

    pool = Pool(32)
    for folder in src_folder:
        for file in os.listdir(folder):
            if not file.endswith(".txt"):
                continue
            file_path = os.path.join(folder, file)
            out_path = os.path.join(args.outputs, file.replace(".txt", "_tokenized.txt"))
            pool.apply_async(create_vocab, (file_path, out_path,))
    pool.close()
    pool.join()


if __name__ == '__main__':
    tokenize()
