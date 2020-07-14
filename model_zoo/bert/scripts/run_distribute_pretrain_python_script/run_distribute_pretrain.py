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
"""distribute pretrain script for bert model"""
import os
import json
import multiprocessing
from argparse import ArgumentParser


def parse_args():
    """
    parse args .

    Args:

    Returns:
        args.

    Examples:
        >>> parse_args()
    """
    parser = ArgumentParser(description="mindspore distributed training")
    parser.add_argument("--epoch_size", type=int, default="1", help="Epoch size, default is 1.")
    parser.add_argument("--data_dir", type=str, default="", help="Data path, it is better to use absolute path")
    parser.add_argument("--schema_dir", type=str, default="", help="Schema path, it is better to use absolute path")
    parser.add_argument("--hccl_config_dir", type=str, default="", help="Hccl config path,"
                                                                        " it is better to use absolute path")

    args = parser.parse_args()
    return args


def distribute_pretrain():
    """
    distribute pretrain scripts. The number of D chips can be automatically allocated
    based on the device_num set in hccl config file, You don not need to specify that.
    """
    print("start", __file__)
    args = parse_args()

    print("hccl_config_dir:", args.hccl_config_dir)
    os.environ['MINDSPORE_HCCL_CONFIG_PATH'] = args.hccl_config_dir
    os.environ['RANK_TABLE_FILE'] = args.hccl_config_dir

    cores = multiprocessing.cpu_count()
    print("the number of logical core:", cores)

    with open(args.hccl_config_dir, "r", encoding="utf-8") as fin:
        hccl_config = json.loads(fin.read())
        rank_size = hccl_config["group_list"][0]["device_num"]
    os.environ['RANK_SIZE'] = rank_size
    print("rank_size:", rank_size)
    avg_core_per_rank = int(int(cores) / int(rank_size))
    core_gap = avg_core_per_rank - 1
    print("avg_core_per_rank:", avg_core_per_rank)

    for instance in hccl_config["group_list"][0]["instance_list"]:
        device_id = instance["devices"][0]["device_id"]
        rank_id = instance["rank_id"]
        print("\nstart training for rank " + str(rank_id) + ", device " + str(device_id) + ":")
        print("rank_id:", rank_id)
        print("device_id:", device_id)

        start = int(rank_id) * int(avg_core_per_rank)
        end = start + core_gap
        cmdopt = str(start) + "-" + str(end)

        os.environ["DEVICE_ID"] = device_id
        os.environ["RANK_ID"] = rank_id
        os.environ["DEPLOY_MODE"] = "0"
        os.environ["GE_USE_STATIC_MEMORY"] = "1"

        os.system("rm -rf LOG" + str(device_id))
        os.system("mkdir ./LOG" + str(device_id))
        os.system("cp *.py ./LOG" + str(device_id))
        os.system("mkdir -p ./LOG" + str(device_id) + "/ms_log")
        os.system("env > ./LOG" + str(device_id) + "/env.log")

        cur_dir = os.getcwd()
        os.environ["GLOG_log_dir"] = cur_dir + "/LOG" + str(device_id) + "/ms_log"
        os.environ["GLOG_logtostderr"] = "0"

        print("core_nums:", cmdopt)
        print("epoch_size:", str(args.epoch_size))
        print("data_dir:", args.data_dir)
        print("schema_dir:", args.schema_dir)
        print("log_file_dir: ./LOG" + str(device_id) + "/log.txt")

        os.system('taskset -c ' + cmdopt + ' python ./run_pretrain.py  \
        --distribute="true" \
        --epoch_size=' + str(args.epoch_size) + ' \
        --device_id=' + str(device_id) + ' \
        --device_num=' + str(rank_size) + ' \
        --enable_save_ckpt="true" \
        --enable_lossscale="true" \
        --do_shuffle="true" \
        --enable_data_sink="true" \
        --data_sink_steps=10 \
        --save_checkpoint_path="./checkpoint/" \
        --train_steps=100 \
        --save_checkpoint_steps=10 \
        --save_checkpoint_num=10 \
        --data_dir=' + args.data_dir + ' \
        --schema_dir=' + args.schema_dir + ' >./LOG' + str(device_id) + '/log.txt 2>&1 &')


if __name__ == "__main__":
    distribute_pretrain()
