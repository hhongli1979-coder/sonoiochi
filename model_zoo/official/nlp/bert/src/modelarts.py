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
import glob
import os
import shutil

import mindspore.common.dtype as mstype
import numpy as np
from mindspore import Tensor, load_checkpoint, export
from mindspore.communication.management import get_rank

from src.bert_for_finetune import BertNER
from src.finetune_eval_config import bert_net_cfg
from src.finetune_eval_model import BertNERModel

OUTPUT_PATH = "/cache/model/"
DATA_PATH = "/cache/data"
_global_sync_count = 0


def get_device_id():
    device_id = os.getenv('DEVICE_ID', '0')
    return int(device_id)


def get_device_num():
    device_num = os.getenv('RANK_SIZE', '1')
    return int(device_num)


def sync_data(from_path, to_path):
    """
    Download data from remote obs to local directory
    if the first url is remote url and the second one is local path
    Upload data from local directory to remote obs in contrast.
    """
    import moxing as mox
    import time
    global _global_sync_count
    sync_lock = "/tmp/copy_sync.lock" + str(_global_sync_count)
    _global_sync_count += 1

    # Each server contains 8 devices as most.
    if get_device_id() % min(get_device_num(), 8) == 0 and not os.path.exists(sync_lock):
        print("from path: ", from_path)
        print("to path: ", to_path)
        mox.file.copy_parallel(from_path, to_path)
        print("===finish data synchronization===")
        try:
            os.mknod(sync_lock)
        except IOError:
            pass
        print("===save flag===")

    while True:
        if os.path.exists(sync_lock):
            break
        time.sleep(1)

    print("Finish sync data from {} to {}.".format(from_path, to_path))


def modelarts_preposs(args):
    """
    1. set env
    2. copy input data from obs to local directory
    """
    args.device_id = get_device_id()
    args.device_num = get_device_num()

    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH, 0o755)
    sync_data(args.data_url, DATA_PATH)
    args.data_dir = DATA_PATH
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH, 0o755)
    args.save_checkpoint_path = OUTPUT_PATH


def modelarts_postposs(args):
    """
    copy output model from local directory to obs
    """
    ckpt_save_dir = args.save_checkpoint_path
    if args.distribute == "true":
        ckpt_save_dir = os.path.join(args.save_checkpoint_path,
                                     'ckpt_{}'.format(str(get_rank())))
    sync_data(ckpt_save_dir, args.train_url)


def modelarts_ner_preposs(args):
    """
    1. set env
    2. copy input data from obs to local directory,
       set train or eval data file,
       if label_file or vocab_file need, reset their path
       if ckpt model, reset their path
    """
    args.device_id = get_device_id()
    args.device_num = get_device_num()

    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH, 0o755)
    sync_data(args.data_url, DATA_PATH)
    if args.do_train.lower() == "true":
        args.train_data_file_path = os.path.join(DATA_PATH, args.train_data_file_path)
    if args.do_eval.lower() == "true":
        args.eval_data_file_path = os.path.join(DATA_PATH, args.eval_data_file_path)
    if args.vocab_file_path:
        args.vocab_file_path = os.path.join(DATA_PATH, args.vocab_file_path)
    if args.label_file_path:
        args.label_file_path = os.path.join(DATA_PATH, args.label_file_path)
    if args.load_pretrain_checkpoint_path:
        args.load_pretrain_checkpoint_path = \
            os.path.join(DATA_PATH, args.load_pretrain_checkpoint_path)
    if args.load_finetune_checkpoint_path:
        args.load_finetune_checkpoint_path = \
            os.path.join(DATA_PATH, args.load_finetune_checkpoint_path)

    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH, 0o755)
    args.save_finetune_checkpoint_path = OUTPUT_PATH


def modelarts_ner_postposs(args, labels, tag_to_index):
    """
    1. export air model
    2. copy output model from local directory to obs
    """
    if args.use_crf.lower() == "true":
        net = BertNER(bert_net_cfg, args.batch_size, False, num_labels=labels,
                      use_crf=True, tag_to_index=tag_to_index)
    else:
        net = BertNERModel(bert_net_cfg, False, labels, use_crf=(args.use_crf.lower() == "true"))

    ckpt_list = glob.glob("/cache/model/*.ckpt")
    if not ckpt_list:
        print("ckpt file not generated.")
        return
    ckpt_list.sort(key=os.path.getmtime)
    print("====================%s" % ckpt_list[-1])
    load_checkpoint(ckpt_list[-1], net=net)
    net.set_train(False)

    input_ids = Tensor(np.zeros([args.batch_size, bert_net_cfg.seq_length]), mstype.int32)
    input_mask = Tensor(np.zeros([args.batch_size, bert_net_cfg.seq_length]), mstype.int32)
    token_type_id = Tensor(np.zeros([args.batch_size, bert_net_cfg.seq_length]), mstype.int32)
    label_ids = Tensor(np.zeros([args.batch_size, bert_net_cfg.seq_length]), mstype.int32)
    if args.use_crf.lower() == "true":
        input_data = [input_ids, input_mask, token_type_id, label_ids]
    else:
        input_data = [input_ids, input_mask, token_type_id]
    export(net, *input_data, file_name="bert_ner", file_format="AIR")
    if not os.path.exists("bert_ner.air"):
        print("export air error, model not generated.")
        return
    shutil.move(os.path.realpath("bert_ner.air"), OUTPUT_PATH)
    sync_data(OUTPUT_PATH, args.train_url)