# Copyright 2025 Huawei Technologies Co., Ltd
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

from tests.mark_utils import arg_mark
from mindspore.ops.operations._custom_ops_utils import CustomRegInfoGenerator, CustomCodeGenerator


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_abs_reg_info_generator():
    """
    Feature: Custom op testcase
    Description: Test case for generating registration info of Abs op.
    Expectation: The generated registration info matches the expected structure.
    """
    reg_info_generator = CustomRegInfoGenerator("Abs")
    reg_info = reg_info_generator.generate_custom_reg_op()
    expect_reg_info = {'op_name': 'Add', 'inputs': [{'index': 0, 'name': 'x1', 'paramType': 'required'},
                                                    {'index': 1, 'name': 'x2', 'paramType': 'required'}],
                       'outputs': [{'index': 0, 'name': 'y', 'paramType': 'required'}], 'attr': [], 'fusion_type': '',
                       'dtype_format': [], 'target': 'Ascend'}
    assert reg_info == expect_reg_info


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_abs_grad_reg_info_generator():
    """
    Feature: Custom op testcase
    Description: Test case for generating registration info of AbsGrad op.
    Expectation: The generated registration info matches the expected structure.
    """
    reg_info_generator = CustomRegInfoGenerator("AbsGrad")
    reg_info = reg_info_generator.generate_custom_reg_op()
    expect_reg_info = {'op_name': 'Add', 'inputs': [{'index': 0, 'name': 'x1', 'paramType': 'required'},
                                                    {'index': 1, 'name': 'x2', 'paramType': 'required'}],
                       'outputs': [{'index': 0, 'name': 'y', 'paramType': 'required'}], 'attr': [], 'fusion_type': '',
                       'dtype_format': [], 'target': 'Ascend'}
    assert reg_info == expect_reg_info


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_add_code_generator():
    """
    Feature: Custom op testcase
    Description: Test case for generating code of Add op.
    Expectation: The generated code matches the baseline code.
    """
    reg_info_generator = CustomRegInfoGenerator("Add")
    reg_info = reg_info_generator.generate_custom_reg_op()
    expect_reg_info = {'op_name': 'Add', 'inputs': [{'index': 0, 'name': 'x1', 'paramType': 'required'},
                                                    {'index': 1, 'name': 'x2', 'paramType': 'required'}],
                       'outputs': [{'index': 0, 'name': 'y', 'paramType': 'required'}], 'attr': [], 'fusion_type': '',
                       'dtype_format': [], 'target': 'Ascend'}
    assert reg_info == expect_reg_info

    code_generator = CustomCodeGenerator()
    callback_func = code_generator.generate_code("Add", reg_info)
    with open("./callback_func/add_baseline.cc", "r", encoding="utf-8") as file:
        file_content = file.read()
        assert ''.join(file_content.split()) == ''.join(callback_func.split())


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_sort_code_generator():
    """
    Feature: Custom op testcase
    Description: Test case for generating code of Sort op.
    Expectation: The generated code matches the baseline code.
    """
    reg_info_generator = CustomRegInfoGenerator("Sort")
    reg_info = reg_info_generator.generate_custom_reg_op()
    expect_reg_info = {'op_name': 'Sort', 'inputs': [{'index': 0, 'name': 'x', 'paramType': 'required'}],
                       'outputs': [{'index': 0, 'name': 'y1', 'paramType': 'required'},
                                   {'index': 1, 'name': 'y2', 'paramType': 'required'}],
                       'attr': [{'name': 'axis', 'paramType': 'optional', 'type': 'int', 'defaultValue': 'all'},
                                {'name': 'descending', 'paramType': 'optional', 'type': 'bool', 'defaultValue': 'all'},
                                {'name': 'stable', 'paramType': 'optional', 'type': 'bool', 'defaultValue': 'all'}],
                       'fusion_type': '', 'dtype_format': [], 'target': 'Ascend'}
    assert reg_info == expect_reg_info

    code_generator = CustomCodeGenerator()
    callback_func = code_generator.generate_code("Sort", reg_info)
    with open("./callback_func/sort_baseline.cc", "r", encoding="utf-8") as file:
        file_content = file.read()
        assert ''.join(file_content.split()) == ''.join(callback_func.split())
