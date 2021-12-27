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
def test_ResNext50_ImageNet2012():
    cur_path = os.getcwd()
    model_path = "{}/../../../../model_zoo/official/cv".format(cur_path)
    model_name = "resnext50"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, model_name)
    old_list = ["model.train(args.max_epoch, de_dataset, callbacks=callbacks, dataset_sink_mode=True)"]
    new_list = ["model.train(4, de_dataset, callbacks=callbacks, dataset_sink_mode=True, sink_size=100)"]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "train.py"))

    dataset_path = os.path.join(utils.data_root, "imagenet/imagenet_original/train")
    exec_network_shell = "cd {}; sh scripts/run_distribute_train.sh {} {}"\
        .format(model_name, utils.rank_table_path, dataset_path)
    os.system(exec_network_shell)

    cmd = "ps -ef | grep train.py | grep data_dir | grep -v grep"
    ret = utils.process_check(120, cmd)
    assert ret

    log_file = os.path.join(cur_model_path, "LOG0/log.txt")
    pattern1 = r"\, loss:([\d\.\+]+)\, mean_fps"
    loss = utils.parse_log_file(pattern1, log_file)[-1]
    print("loss is", loss)
    assert loss < 10.0

    pattern2 = r"mean_fps:([\d\.\+]+)imgs"
    mean_fps_list = utils.parse_log_file(pattern2, log_file)[1:]
    print("mean_fps_list is", mean_fps_list)
    assert sum(mean_fps_list) / len(mean_fps_list) < 8600
