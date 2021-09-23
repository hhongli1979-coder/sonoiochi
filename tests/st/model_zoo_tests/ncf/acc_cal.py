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
import os
import argparse
import numpy as np


parser = argparse.ArgumentParser(description="NCF accuracy calculation")
parser.add_argument('--result_Files', type=str, default='../00_acl_multi_input/result_Files', help="Result path")
args_opt = parser.parse_args()

class NCFMetric():
    """NCF metrics method"""
    def __init__(self):
        self.hr = []
        self.ndcg = []

    def hit(self, gt_item, pred_items):
        if gt_item in pred_items:
            return 1
        return 0

    def ndcg_function(self, gt_item, pred_items):
        if gt_item in pred_items:
            index = pred_items.index(gt_item)
            return np.reciprocal(np.log2(index + 2))
        return 0

    def update(self, indices, items, weights):
        """Update hr and ndcg"""
        num_user = items.shape[0]
        for user in range(num_user):
            if weights[user]:
                recommends = items[user][indices[user]].tolist()
                user_items = items[user].tolist()[-1]
                self.hr.append(self.hit(user_items, recommends))
                self.ndcg.append(self.ndcg_function(user_items, recommends))

    def eval(self):
        return np.mean(self.hr), np.mean(self.ndcg)


if __name__ == '__main__':
    metrics = NCFMetric()
    rst_path = args_opt.result_Files

    for i in range(len(os.listdir(rst_path))//3):
        indice_name = rst_path + "/output_0_in_ml_1m_dataset_of_ncf_bs_160000_" + str(i) +".bin"
        item_name = rst_path + "/output_1_in_ml_1m_dataset_of_ncf_bs_160000_" + str(i) +".bin"
        weight_name = rst_path + "/output_2_in_ml_1m_dataset_of_ncf_bs_160000_" + str(i) +".bin"

        batch_indices = np.fromfile(indice_name, np.int32).reshape(1600, 10)
        batch_items = np.fromfile(item_name, np.int32).reshape(1600, 100)
        metric_weights = np.fromfile(weight_name, np.bool_)

        metrics.update(batch_indices, batch_items, metric_weights)

    out = metrics.eval()
    print("="*20)
    print("EvalCallBack: HR = {}, NDCG = {}".format(out[0], out[1]))

