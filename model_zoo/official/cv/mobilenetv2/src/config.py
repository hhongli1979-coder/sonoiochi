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
network config setting, will be used in train.py and eval.py
"""
import os

from easydict import EasyDict as ed

def set_config(args):
    if args.platform == "GPU":
        config = ed({
            "ccl":"nccl",
            "platform": args.platform,
        })

    elif args.platform == "CPU":
        config = ed({
            "platform": args.platform,

        })
        
    elif args.platform == "Ascend":
        config = ed({
            "ccl":"hccl",
            "platform": args.platform,
            "device_id": int(os.getenv('DEVICE_ID')),
            "rank_id": int(os.getenv('RANK_ID')),
            "rank_size": int(os.getenv('RANK_SIZE')),
            "run_distribute": int(os.getenv('RANK_SIZE')) > 1.
        })
    else:
        raise ValueError("Unsupport platform.")

    return config

