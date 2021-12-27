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
import pytest

from tests.st.model_zoo_tests import utils


@pytest.mark.level0
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.env_single
def test_openpose():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    model_path = "{}/../../../../model_zoo/official/cv".format(cur_path)
    model_name = "openpose"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, model_name)
    old_list = ["./vgg_model/vgg19-0-97_5004.ckpt",
                "./dataset",
                "'max_epoch_train_NP': 80,"]
    new_list = [os.path.join(utils.ckpt_root, "openpose/vgg19_ascend.ckpt"),
                os.path.join(utils.data_root, "coco/coco2017/"),
                "'max_epoch_train_NP': 5,"]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "src/config.py"))
    old_list = ["img = cv2.imread"]
    new_list = ["if not os.path.exists(img_path): continue\\n        img = cv2.imread"]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "src/dataset.py"))
    old_list = ["dataset_sink_mode=False", "ignore_mask_train"]
    new_list = ["dataset_sink_mode=True, sink_size=20", "ignore_mask_train2017"]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "train.py"))
    exec_network_shell = "cd {0}/scripts; sh run_distribute_train.sh {1}".format(cur_model_path, utils.rank_table_path)
    ret = os.system(exec_network_shell)
    assert ret == 0
    cmd = "ps -ef |grep train.py | grep person_keypoints_train2017 | grep -v grep"
    ret = utils.process_check(400, cmd)
    assert ret
    log_file = os.path.join(cur_model_path, "scripts/train_parallel{}/log.txt")
    for i in range(8):
        per_step_time = utils.get_perf_data(log_file.format(i))
        assert per_step_time < 1371
    loss_list = []
    for i in range(8):
        loss = utils.get_loss_data_list(log_file.format(i))
        print("loss is", loss[-1])
        loss_list.append(loss[-1])
    assert sum(loss_list) / len(loss_list) < 0.068
