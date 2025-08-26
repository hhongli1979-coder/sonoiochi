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
"""
Generate distributed operator register python files.
"""
import common.gen_utils as gen_utils
from common.template import Template

class DistributedOpGenerator:
    """Generates distributed operator registration code from YAML files"""

    def __init__(self):
        """Initialize the generator with appropriate templates"""
        self.import_template = Template("""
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

from mindspore.parallel.spmd.ops.parallel_matmul import MatMulDistributedOp, MatMulExtDistributedOp
from mindspore.parallel.spmd.ops.parallel_elementwise import ElementWiseDistributedOp
from mindspore.parallel.spmd.ops.parallel_topk import TopKDistributedOp

${operator_definitions}
""")

        self.operator_template = Template("""${dist_op_name} = ${distributed_op_class}("${operator_name}")""")

    def generate_operator_definitions(self, ops_data):
        """Generate operator definition lines from operator data"""
        definitions = []
        for op_name, op_info in ops_data.items():
            op_definition = self.operator_template.replace(
                dist_op_name=op_info['dist_op_name'],
                distributed_op_class=op_info['distributed_op_class'],
                operator_name=op_name
            )
            definitions.append(op_definition)
        return definitions

    def generate(self, yaml_dir, work_dir, file_name="distributed_op_init.py"):
        """
        Generate the distributed operator registration code

        Args:
            yaml_dir: Directory containing YAML files with operator definitions
            work_dir: Directory to save the generated code
            file_name: Name of the generated Python file
        """
        ops_data = gen_utils.safe_load_yaml_from_dir(yaml_dir)

        operator_definitions = self.generate_operator_definitions(ops_data)

        full_code = self.import_template.replace(
            operator_definitions=operator_definitions
        )

        gen_utils.save_file(work_dir, file_name, full_code)
