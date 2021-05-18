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


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_ocean_model():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    model_path = "{}/../../../../model_zoo/research/hpc".format(cur_path)
    model_name = "ocean_model"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, model_name)
    data_path = os.path.join(utils.data_root, "seamount/seamount65_49_21.nc")
    log_file = os.path.join(cur_model_path, "train.log")
    exec_network_shell = "cd ocean_model; mkdir output; python train.py --file_path={} "\
                         "--outputs_path=./output/ &> {}".format(data_path, log_file)
    ret = os.system(exec_network_shell)
    assert ret == 0
    filename = "et_10.npy"
    assert os.path.exists(os.path.join(cur_model_path, "output", filename))
