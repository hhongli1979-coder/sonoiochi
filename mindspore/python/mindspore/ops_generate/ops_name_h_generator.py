import os

import gen_constants as K
import gen_utils
import pyboost_utils

# refactored
from op_proto import OpProto
import template

from base_generator import BaseGenerator


class OpsNameHGenerator(BaseGenerator):
    def __init__(self):
        self.op_name_op_def_template = template.Template(K.OP_NAME_OP_DEF)
        self.op_def_body_template = template.Template("""constexpr auto kName${k_name_op} = "${k_name_op}";\n""")

    def generate(self, work_path, op_protos: list[OpProto]):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        op_name_gen_list = []
        for op_proto in op_protos:
            k_name_op = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
            op_name_gen_list.append(self.op_def_body_template.replace(k_name_op=k_name_op))

        op_name_code = self.op_name_op_def_template.replace(ops_namespace_body=op_name_gen_list)

        op_name_code = template.CC_LICENSE_STR + op_name_code

        save_path = os.path.join(work_path, K.MS_OP_DEF_AUTO_GENERATE_PATH)
        file_name = "gen_ops_name.h"
        gen_utils.save_file(save_path, file_name, op_name_code)
