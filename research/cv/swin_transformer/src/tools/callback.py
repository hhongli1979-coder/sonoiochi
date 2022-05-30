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
"""callback function"""

import os
import stat
from mindspore.train.callback import Callback
from mindspore import save_checkpoint

class EvaluateCallBack(Callback):
    """EvaluateCallBack"""

    def __init__(self, model, eval_dataset, src_url, rank, save_best_ckpt=True,
                 best_ckpt_name="best_acc.ckpt"):
        super(EvaluateCallBack, self).__init__()
        self.model = model
        self.eval_dataset = eval_dataset
        self.src_url = src_url
        self.rank = rank
        self.best_ckpt_path = os.path.join(src_url, best_ckpt_name)
        self.save_best_ckpt = save_best_ckpt
        self.best_acc = 0.

    def epoch_end(self, run_context):
        """
            Test when epoch end, save best model with best.ckpt.
        """
        cb_params = run_context.original_args()
        cur_epoch_num = cb_params.cur_epoch_num
        result = self.model.eval(self.eval_dataset)
        if result["acc"] >= self.best_acc:
            self.best_acc = result["acc"]
            if self.save_best_ckpt:
                if os.path.exists(self.best_ckpt_path):
                    self.remove_ckpoint_file(self.best_ckpt_path)
                save_checkpoint(cb_params.train_network, self.best_ckpt_path)
                print("epoch: {}, update best ckpt at: {}".format(cur_epoch_num, self.best_ckpt_path), flush=True)
        print("rank id is: %s, epoch: %s acc: %s, best acc is %s" %
              (self.rank, cb_params.cur_epoch_num, result["acc"], self.best_acc), flush=True)

    def remove_ckpoint_file(self, file_name):
        """Remove the specified checkpoint file from this checkpoint manager and also from the directory."""
        try:
            os.chmod(file_name, stat.S_IWRITE)
            os.remove(file_name)
        except OSError:
            print("OSError, failed to remove the older ckpt file %s.", file_name, flush=True)
        except ValueError:
            print("ValueError, failed to remove the older ckpt file %s.", file_name, flush=True)