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
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_single
def test_retinaface_resnet50():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    model_path = "{}/../../../../model_zoo/official/cv".format(cur_path)
    model_name = "retinaface_resnet50"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, model_name)
    train_data_path = os.path.join(utils.data_root, "widerface/label.txt")
    pretrain_ckpt_path = os.path.join(utils.ckpt_root, "retinaface/resnet50.ckpt")
    old_list = ["'epoch': 100,",
                "'save_checkpoint_steps': 2000,",
                "'training_dataset': './data/widerface/train/label.txt',",
                "'pretrain_path': './data/res50_pretrain.ckpt'"]
    new_list = ["'epoch': 1,",
                "'save_checkpoint_steps': 402,",
                "'training_dataset': '{}',".format(train_data_path),
                "'pretrain_path': '{}'".format(pretrain_ckpt_path)]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "src/config.py"))
    old_list = ["sink_mode=True", "model.train(max_epoch,"]
    new_list = ["sink_mode=True, sink_size=100", "model.train(4,"]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "train.py"))
    exec_network_shell = "cd retinaface_resnet50; bash scripts/run_distribute_gpu_train.sh 4 1,2,3,4"
    os.system(exec_network_shell)
    cmd = "ps -ef | grep train.py | grep -v grep"
    ret = utils.process_check(200, cmd)
    assert ret
    log_file = os.path.join(cur_model_path, "train.log")
    per_step_time = utils.get_perf_data(log_file)
    assert per_step_time < 544.0
    print("per_step_time is", per_step_time)
    loss_list = utils.get_loss_data_list(log_file)[-4:]
    print("loss_list is", loss_list)
    assert sum(loss_list) / len(loss_list) < 8.5
