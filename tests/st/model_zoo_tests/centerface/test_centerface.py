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
@pytest.mark.platform_x86_ascend_inference
@pytest.mark.platform_arm_ascend_inference
@pytest.mark.env_onecard
def test_centerface_310infer():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    mindir_file = os.path.join(utils.geir_root, "centerface/centerface.mindir")
    if not os.path.exists(mindir_file):
        raise RuntimeError("there is no directory or file", mindir_file)
    model_path = os.path.join(cur_path, "centerface_310infer")
    mkdir_cmd = "rm -rf {} && mkdir -p {}".format(model_path, model_path)
    assert os.system(mkdir_cmd) == 0

    network_path = "{}/../../../../model_zoo/official/cv/centerface".format(cur_path)
    utils.copy_files(network_path, model_path, "dependency")
    utils.copy_files(network_path, model_path, "src")
    utils.copy_files(network_path, model_path, "scripts")
    utils.copy_files(cur_path, model_path, "acc_mindir_centerface.py")
    utils.copy_files(os.path.join(cur_path, ".."), model_path, "ascend310_infer")
    data_path = os.path.join(utils.data_root, "widerface/test_data")
    log_path = os.path.join(model_path, "infer.log")
    if not os.path.exists(os.path.join(model_path, "ascend310_infer/main"):
        compile_cmd = "cd {}; cmake . && make".format(os.path.join(model_path, ascend310_infer))
        ret = os.system(compile_cmd)
        assert ret == 0
    infer_cmd = " cd {0} && rm -rf result_Files time_Result && mkdir result_Files && mkdir time_Result && " \
                "cd ascend310_infer; ./main --mindir_path={1} --dataset_path={2} --device_id={3} > {4} 2>&1 " \
        .format(model_path, mindir_file, data_path, 0, log_path)
    ret = os.system(infer_cmd)
    assert ret == 0

    pattern = r"Model execute in (\d+) us"
    step_time_list = utils.parse_log_file(pattern, log_path)
    avg_step_time = sum(step_time_list) / len(step_time_list)
    print("avg step time is", avg_step_time)

    setup_cmd = "cd {0}; bash setup_make.sh {1}".format(cur_path, model_path)
    ret = os.system(setup_cmd)
    assert ret == 0

    ground_truth_path = os.path.join(utils.data_root, "wider_face/ground_truth")
    eval_log_path = os.path.join(model_path, "eval.log")
    eval_cmd = "cd {0};python acc_mindir_centerface.py --ground_truth_path={1} --result_dir={2}" \
               " --data_dir={3} > {4} 2>&1 ".format(model_path, ground_truth_path,
                                                    os.path.join(model_path, "result_Files"),
                                                    data_path, eval_log_path)
    ret = os.system(eval_cmd)
    assert ret == 0
