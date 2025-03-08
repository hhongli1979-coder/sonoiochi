# Copyright 2024 Huawei Technologies Co., Ltd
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
"""
Module for generating C++ header files with operator name definitions.

This module defines the `OpsNameHGenerator` class, which produces C++ code to define
constants for operator names based on given prototypes.
"""

import os

import common.gen_constants as K
import common.gen_utils as gen_utils
import common.template as template
from common.base_generator import BaseGenerator
from pyboost import pyboost_utils


OP_NAME_OP_DEF = """
#ifndef MINDSPORE_CORE_OP_NAME_H_
#define MINDSPORE_CORE_OP_NAME_H_

namespace mindspore::ops {
$ops_namespace_body

enum OP_NAME_INDEX {
$ops_nameindex_body
};
}  // namespace mindspore::ops

#endif  // MINDSPORE_CORE_OP_NAME_H_
"""


class OpsNameHGenerator(BaseGenerator):
    """
    Class for generating C++ header files containing operator name constants.
    """

    def __init__(self):
        """
        Initializes the OpsNameHGenerator instance.
        """
        self.op_name_op_def_template = template.Template(OP_NAME_OP_DEF)
        self.op_def_body_template = template.Template("""constexpr auto kName${k_name_op} = "${k_name_op}";\n""")
        self.op_def_name_index_template = template.Template("""  kName${k_name_op}Index,\n""")

    def generate(self, work_path, op_protos, op_protos_with_deprecated):
        """
        Generates C++ code for operator names and saves it to a header file.

        Args:
            work_path (str): The directory to save the generated files.
            op_protos (list): A list of operator prototypes.
            op_protos_with_deprecated (list): A list of operator prototypes with deprecated ones.

        Returns:
            None
        """
        op_name_gen_list = []
        op_name_index_list = []
        for op_proto in op_protos:
            k_name_op = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
            op_name_gen_list.append(self.op_def_body_template.replace(k_name_op=k_name_op))

        # We create enum from universe of all prototypes.
        for op_protos_deprecated in op_protos_with_deprecated:
            k_name_op = pyboost_utils.get_op_name(op_protos_deprecated.op_name, op_protos_deprecated.op_class.name)
            op_name_index_list.append(self.op_def_name_index_template.replace(k_name_op=k_name_op))
            if op_protos_deprecated.op_view:
                # compatibility of graph mode for view operator
                op_name_index_list.append("  kName" + k_name_op + "ViewIndex,\n")

        # To maintain compatibility of graph mode we add a special operator.
        op_name_index_list.append("  kNameGEGraphOpIndex,\n")

        op_name_index_list.append("  OP_COUNT\n")

        op_name_code = self.op_name_op_def_template.replace(ops_namespace_body=op_name_gen_list,
                                                            ops_nameindex_body=op_name_index_list)

        op_name_code = template.CC_LICENSE_STR + op_name_code

        save_path = os.path.join(work_path, K.MS_OP_DEF_AUTO_GENERATE_PATH)
        file_name = "gen_ops_name.h"
        gen_utils.save_file(save_path, file_name, op_name_code)
