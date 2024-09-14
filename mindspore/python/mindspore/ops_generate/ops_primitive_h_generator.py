import os

import gen_constants as K
import gen_utils
import pyboost_utils

# refactored
from op_proto import OpProto
import template

from base_generator import BaseGenerator


class OpsPrimitiveHGenerator(BaseGenerator):
    def __init__(self):
        self.op_prim_op_def_template = template.Template(K.OP_PRIM_OP_DEF)
        self.op_def_template = template.Template(
            "GVAR_DEF(PrimitivePtr, kPrim${k_name_op}, std::make_shared<Primitive>(ops::kName${k_name_op}))\n")

    def generate(self, work_path, op_protos: list[OpProto]):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        ops_prim_gen_list = []
        for op_proto in op_protos:
            k_name_op = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
            ops_prim_gen_list.append(self.op_def_template.replace(k_name_op=k_name_op))

        op_prim_op_def = self.op_prim_op_def_template.replace(auto_gen_path=K.MS_OP_DEF_AUTO_GENERATE_PATH,
                                                              ops_prim_gen=ops_prim_gen_list)

        res_str = template.CC_LICENSE_STR + op_prim_op_def

        save_path = os.path.join(work_path, K.MS_OP_DEF_AUTO_GENERATE_PATH)
        file_name = "gen_ops_primitive.h"
        gen_utils.save_file(save_path, file_name, res_str)
