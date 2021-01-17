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
#################test textrcnn example on sst########################
python eval.py
"""
import os
import argparse
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.nn.metrics import Accuracy
from mindspore import context
from mindspore.train.model import Model
import mindspore.nn as nn
from src.textrcnn import TextRCNN
from src.dataset import SST5
from src.config import ModelConfig, TrainConfig

def load_dataset(train_config):
    """
    load data from data_url
    """
    instance = SST5(root_dir=train_config.data_path, max_length=train_config.seq_length,
                    word2vector_path=train_config.glove_path, embed_pretrained=True)
    test_dataset = instance.create_test_dataset(batch_size=64)
    return test_dataset, instance

def load_ckpt(args):
    """
    load checkpoint files
    """
    ckpt_files = list()
    if os.path.isdir(args.ckpt_path):
        ckpt_dir = args.ckpt_path
        # scan the ckpt directory and pick up checkpoint file
        for _, _, files in os.walk(ckpt_dir):
            for file in sorted(files):
                if 'ckpt' in file:
                    ckpt_files.append(os.path.join(ckpt_dir, file))
                    print("[INFO] file: ", file)
            break
    elif os.path.isfile(args.ckpt_path):
        ckpt_files.append(args.ckpt_path)
    else:
        print("ckpt_path is neither a dir or a file!")
        raise ValueError
    return ckpt_files


def load_model(instance, train_config):
    """
    load model
    """
    model_config = ModelConfig(vocab_size=instance.get_dict_size(), batch_size=train_config.batch_size,
                               seq_length=train_config.seq_length, embed_table=instance.get_embed_table())
    print("[INFO] ============Load network TextRCNN============")
    print("                      embedding -> RNN              ")
    print("              /              |                \\")
    print("left context[55, 300]  word embedding[55, 300]  right context[55, 300]")
    print("             \\               |                /")
    print("                          concat [55, 900]       ")
    print("                             |                   ")
    print("                      dense1 [55, 400]           ")
    print("                             |                   ")
    print("                           tanh                  ")
    print("                             |                   ")
    print("                         max-pooling[400]        ")
    print("                             |                   ")
    print("                        dense2 [5]")
    return TextRCNN(model_config)

# calculate accuracy
def validation(network, checkpoint, dataset):
    """
    calculate accuracy
    """
    param_dict = load_checkpoint(checkpoint)
    load_param_into_net(network, param_dict)
    network.set_train(False)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    model = Model(network, loss_fn=loss, metrics={'acc': Accuracy()})
    accuracy = model.eval(dataset)['acc']
    print("[INFO] accuracy: ", accuracy)
    return accuracy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore Textrcnn evaluation script')
    parser.add_argument('--ckpt_path', required=False, default='./models', help='Location of checkpoint directory.')
    arg = parser.parse_args()

    config = TrainConfig()
    context.set_context(
        mode=context.GRAPH_MODE,
        device_target=config.device_target
    )
    data, ins = load_dataset(config)
    ckpts = load_ckpt(arg)
    net = load_model(ins, config)

    ckpt = ckpts[-1]
    validation_result = validation(network=net, checkpoint=ckpt, dataset=data)

    print('[INFO] validation result: ', validation_result)

