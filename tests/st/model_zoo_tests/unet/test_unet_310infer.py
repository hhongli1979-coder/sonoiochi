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
import os
import pytest

from tests.st.model_zoo_tests import utils


@pytest.mark.level0
@pytest.mark.platform_x86_ascend_inference
@pytest.mark.platform_arm_ascend_inference
@pytest.mark.env_onecard
def test_unet2D_310infer():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    model_path = "{}/../../../../model_zoo/official/cv".format(cur_path)
    model_name = "unet"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, model_name)
    mindir_file = os.path.join(utils.geir_root, "unet/unet.mindir")
    if not os.path.exists(mindir_file):
        raise RuntimeError("there is no directory or file", mindir_file)
    old_list = ["&> acc.log &"]
    new_list = ["&> acc.log"]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "scripts/run_infer_310.sh"))
    dataset_path = os.path.join(utils.data_root, "ISBI")
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    infer_cmd = "cd {0}; bash run_infer_310.sh {1} {2} {3} n".format(os.path.join(cur_model_path, "scripts"),
                                                                     mindir_file,
                                                                     dataset_path, device_id)
    ret = os.system(infer_cmd)
    assert ret == 0

    log_file = os.path.join(cur_model_path, "scripts/infer.log")
    pattern = r"Model execute in (\d+) us"
    step_time_list = utils.parse_log_file(pattern, log_file)
    avg_step_time = sum(step_time_list) / len(step_time_list)
    assert avg_step_time < 120000
    print("avg step time is", avg_step_time)

    log_file = os.path.join(cur_model_path, "scripts/acc.log")
    cmd = "grep -nr \"Cross valid dice coeff\" {} | awk '{{print $NF}}'".format(log_file)
    cross_dice_list = utils.get_loss_data_list(log_file, cmd=cmd)
    print("cross_dice_list is", cross_dice_list)
    assert sum(cross_dice_list) / len(cross_dice_list) > 0.82
