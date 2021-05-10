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
@pytest.mark.env_onecard
def test_mass_export_mindir():
    cur_path = os.path.dirname(os.path.abspath(__file__))
    model_path = "{}/../../../../model_zoo/official/nlp".format(cur_path)
    model_name = "mass"
    utils.copy_files(model_path, cur_path, model_name)
    cur_model_path = os.path.join(cur_path, model_name)

    gigaword_infer_config = os.path.join(cur_model_path, "config/config.json")
    old_list = ["\\\"existed_ckpt\\\": \\\"\\\",",
                "\\\"batch_size\\\": 192,",
                "\\\"vocab_size\\\": 45744,"]
    new_list = ["\\\"existed_ckpt\\\": \\\"{}\\\",".format(os.path.join(utils.ckpt_root, "mass/mass_ascend.ckpt")),
                "\\\"batch_size\\\": 1,",
                "\\\"vocab_size\\\": 32272,"]
    utils.exec_sed_command(old_list, new_list, gigaword_infer_config)
    old_list = ["context.set_context(device_id=args.device_id)", "required=True", "vocab ="]
    new_list = ["context.set_context()", "default=\\\"\\\"", "\\#vocab ="]
    utils.exec_sed_command(old_list, new_list, os.path.join(cur_model_path, "export.py"))

    export_file = "giga_64_bs_1"
    exec_export_shell = "cd {0};python -u export.py --file_name={1} --file_format=MINDIR --gigaword_infer_config={2}"\
        .format(cur_model_path, export_file, gigaword_infer_config)

    ret = os.system(exec_export_shell)
    assert ret == 0
    assert os.path.exists(os.path.join(cur_model_path, "{}.mindir".format(export_file)))
