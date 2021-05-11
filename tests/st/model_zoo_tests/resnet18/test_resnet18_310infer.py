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

@pytest.mark.level2
@pytest.mark.platform_x86_ascend_inference
@pytest.mark.platform_arm_ascend_inference
@pytest.mark.env_onecard
def test_resnet18_310infer():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    model_path = "{}/../../../../model_zoo/official/cv".format(cur_path)
    model_name = "resnet"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, "resnet")
    mindir_file = os.path.join(utils.geir_root, "resnet18_imagenet/resnet18_imagenet_bs_1.mindir")
    if not os.path.exists(mindir_file):
        raise RuntimeError("there is no directory or file", mindir_file)
    data_path = os.path.join(utils.data_root, "imagenet/imagenet_original/val")
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    infer_cmd = "cd {0}/scripts; sh -x run_infer_310.sh {1} {2} {3} 2>&1"\
        .format(cur_model_path, mindir_file, data_path, device_id)
    ret = os.system(infer_cmd)
    assert ret == 0
    cmd = "ps -ef | grep postprocess.py | grep -v grep"
    ret = utils.process_check(120, cmd)
    assert ret

    pattern = r"Model execute in (\d+) us"
    step_time_list = utils.parse_log_file(pattern, os.path.join(cur_path, model_name, "scripts/infer.log"))
    avg_step_time = sum(step_time_list) / len(step_time_list)
    print("avg step time is", avg_step_time)
    assert avg_step_time < 3380

    pattern1 = r"top1 accuracy: ([\d\.]+),"
    pattern2 = r"top5 accuracy: ([\d\.]+),"
    top1_acc = utils.parse_log_file(pattern1, os.path.join(cur_model_path, "scripts/acc.log"))[0]
    top5_acc = utils.parse_log_file(pattern2, os.path.join(cur_model_path, "scripts/acc.log"))[0]
    assert top1_acc > 0.63
    assert top5_acc > 0.80
