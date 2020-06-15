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
"""Evaluation api."""
import os
import argparse
import pickle
import numpy as np

from mindspore.common import dtype as mstype

from model_zoo.mass.src.transformer import infer
from model_zoo.mass.src.transformer import TransformerConfig
from model_zoo.mass.src.utils import ngram_ppl
from model_zoo.mass.src.utils import Dictionary

parser = argparse.ArgumentParser(description='transformer')
parser.add_argument("--config", type=str, required=True,
                    help="model config json file path.")
parser.add_argument("--output", type=str, required=True,
                    help="result file path.")


def get_config(config):
    config = TransformerConfig.from_json_file(config)
    config.compute_type = mstype.float16
    config.dtype = mstype.float32
    return config


if __name__ == '__main__':
    args, _ = parser.parse_known_args()
    vocab = Dictionary.load_from_persisted_dict(os.path.join(
        os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
        "vocab/all_en.dict.bin"
    ))
    _config = get_config(args.config)
    result = infer(_config)
    with open(args.output, "wb") as f:
        pickle.dump(result, f, 1)

    ppl_score = 0.
    for sample in result:
        sentence_prob = np.array(sample['prediction_prob'], dtype=np.float32)
        ppl = ngram_ppl(sentence_prob, log_softmax=True)
        print(f" | source: {' '.join([vocab[t] for t in sample['source']])} ")
        print(f" | target: {' '.join([vocab[t] for t in sample['target']])} ")
        print(f" | prediction: {' '.join([vocab[t] for t in sample['prediction']])} ")
        print(f" | ppl: {ppl}.")
        ppl_score += ppl

    print(f" | PPL={ppl_score / len(result)}.")
