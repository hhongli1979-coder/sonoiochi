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
"""Generate Cornell Movie Dialog dataset."""
import os
import argparse
from model_zoo.mass.src.dataset import BiLingualDataLoader
from model_zoo.mass.src.language_model import NoiseChannelLanguageModel
from model_zoo.mass.src.utils import Dictionary

parser = argparse.ArgumentParser(description='Generate Cornell Movie Dialog dataset file.')
parser.add_argument("--src_folder", type=str, default="", required=True,
                    help="Raw corpus folder.")
parser.add_argument("--existed_vocab", type=str, default="", required=True,
                    help="Existed vocabulary.")
parser.add_argument("--train_prefix", type=str, default="train", required=True,
                    help="Prefix of train file.")
parser.add_argument("--test_prefix", type=str, default="test", required=True,
                    help="Prefix of test file.")
parser.add_argument("--valid_prefix", type=str, default="valid", required=False,
                    help="Prefix of valid file.")
parser.add_argument("--max_len", type=int, default=32, required=False,
                    help="Max length of sentence.")
parser.add_argument("--output_folder", type=str, default="", required=True,
                    help="Dataset output path.")

if __name__ == '__main__':
    args, _ = parser.parse_known_args()

    dicts = []
    train_src_file = ""
    train_tgt_file = ""
    test_src_file = ""
    test_tgt_file = ""
    valid_src_file = ""
    valid_tgt_file = ""
    for file in os.listdir(args.folder):
        if file.startswith(args.train_prefix) and "src" in file:
            train_src_file = os.path.join(args.folder, file)
        elif file.startswith(args.train_prefix) and "tgt" in file:
            train_tgt_file = os.path.join(args.folder, file)
        elif file.startswith(args.test_prefix) and "src" in file:
            test_src_file = os.path.join(args.folder, file)
        elif file.startswith(args.test_prefix) and "tgt" in file:
            test_tgt_file = os.path.join(args.folder, file)
        elif args.valid_prefix and file.startswith(args.valid_prefix) and "src" in file:
            valid_src_file = os.path.join(args.folder, file)
        elif args.valid_prefix and file.startswith(args.valid_prefix) and "tgt" in file:
            valid_tgt_file = os.path.join(args.folder, file)
        else:
            continue

    vocab = Dictionary.load_from_persisted_dict(args.existed_vocab)

    BiLingualDataLoader(
        src_filepath=os.path.join(args.src_folder, train_src_file),
        tgt_filepath=os.path.join(args.src_folder, train_tgt_file),
        src_dict=vocab, tgt_dict=vocab,
        src_lang="en", tgt_lang="en",
        language_model=NoiseChannelLanguageModel(add_noise_prob=0.),
        max_sen_len=args.max_len
    ).write_to_tfrecord(
        path=os.path.join(
            args.output_folder,
            os.path.basename(train_src_file).replace("src", "").replace(".txt", ".tfrecord")
        )
    )
    BiLingualDataLoader(
        src_filepath=os.path.join(args.src_folder, test_src_file),
        tgt_filepath=os.path.join(args.src_folder, test_tgt_file),
        src_dict=vocab, tgt_dict=vocab,
        src_lang="en", tgt_lang="en",
        language_model=NoiseChannelLanguageModel(add_noise_prob=0.),
        max_sen_len=args.max_len
    ).write_to_tfrecord(
        path=os.path.join(
            args.output_folder,
            os.path.basename(test_src_file).replace("src", "").replace(".txt", ".tfrecord")
        )
    )

    if args.valid_prefix:
        BiLingualDataLoader(
            src_filepath=os.path.join(args.src_folder, valid_src_file),
            tgt_filepath=os.path.join(args.src_folder, valid_tgt_file),
            src_dict=vocab, tgt_dict=vocab,
            src_lang="en", tgt_lang="en",
            language_model=NoiseChannelLanguageModel(add_noise_prob=0.),
            max_sen_len=args.max_len
        ).write_to_tfrecord(
            path=os.path.join(
                args.output_folder,
                os.path.basename(valid_src_file).replace("src", "").replace(".txt", ".tfrecord")
            )
        )

    print(f" | Vocabulary size: {vocab.size}.")
