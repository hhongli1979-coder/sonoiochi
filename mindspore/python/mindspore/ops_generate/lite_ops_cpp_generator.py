import os

import gen_constants as K
import gen_utils
import pyboost_utils

# refactored
from op_proto import OpProto
import template

from base_generator import BaseGenerator


class LiteOpsHGenerator(BaseGenerator):
    def __init__(self):
        self.lite_ops_h_template = template.Template(K.LITE_OPS_H)
        self.lite_ops_class_template = template.op_cc_template
        self.arg_prim_init_template = template.Template("\n"
                                                        "  void set_${arg_name}(const ${dtype} &${arg_name});\n"
                                                        "  ${dtype} get_${arg_name}() const;")

    def generate(self, work_path, op_protos: list[OpProto]):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        lite_ops_h_code_list = []
        for op_proto in op_protos:
            op_name = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
            op_args = op_proto.op_args
            arg_prim_init_str = ""
            for op_arg in op_args:
                if not op_arg.is_prim_init:
                    continue

                arg_name = op_arg.arg_name
                dtype = trans_dtype_for_lite(op_arg.arg_dtype)
                arg_prim_init_str += self.arg_prim_init_template.replace(arg_name=arg_name, dtype=dtype)

            temp = self.lite_ops_class_template.replace(op_name=op_name, arg_prim_init_list=arg_prim_init_str)
            lite_ops_h_code_list.append(temp)

        lite_ops_h = self.lite_ops_h_template.replace(auto_gen_path=K.OP_DEF_AUTO_GENERATE_PATH,
                                                      ops_namespace_body=lite_ops_h_code_list)

        res_str = template.CC_LICENSE_STR + lite_ops_h
        save_path = os.path.join(work_path, K.MS_OP_DEF_AUTO_GENERATE_PATH)
        file_name = "gen_lite_ops.h"
        gen_utils.save_file(save_path, file_name, res_str)


class LiteOpsCcGenerator(BaseGenerator):
    def __init__(self):
        self.lite_ops_cc_template = template.Template(K.LITE_OPS_CC)
        self.op_template = template.op_template
        self.register_primitive_c_template = template.Template("REGISTER_PRIMITIVE_C(kName${op_name}, ${op_name});\n"
                                                               "MIND_API_OPERATOR_IMPL(${op_name}, BaseOperator);\n\n")

    def generate(self, work_path, op_protos: list[OpProto]):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        lite_ops_cc_gen_list = []
        for op_proto in op_protos:
            arg_prim_init_str = ""
            op_name = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
            op_args = op_proto.op_args
            for op_arg in op_args:
                if not op_arg.is_prim_init:
                    continue

                arg_name = op_arg.arg_name
                dtype = trans_dtype_for_lite(op_arg.arg_dtype)
                arg_prim_init_str += self.op_template.replace(op_name=op_name, arg_name=arg_name, dtype=dtype)

            self.register_primitive_c_template.replace(op_name=op_name)
            lite_ops_cc_gen_list.append(arg_prim_init_str + self.register_primitive_c_template.replace(op_name=op_name))

        lite_ops_cc = self.lite_ops_cc_template.replace(auto_gen_path=K.OP_DEF_AUTO_GENERATE_PATH,
                                                        ops_namespace_body=lite_ops_cc_gen_list)

        res_str = template.CC_LICENSE_STR + lite_ops_cc
        save_path = os.path.join(work_path, K.MS_OP_DEF_AUTO_GENERATE_PATH)
        file_name = "gen_lite_ops.cc"
        gen_utils.save_file(save_path, file_name, res_str)


def trans_dtype_for_lite(dtype):
    """
    Translate the data type for lite usage based on the argument information.

    Args:
        arg_info (dict): The argument information containing the dtype.

    Returns:
        str: The translated data type suitable for lite usage.
    """
    type_mappings = {
        "str": "std::string",
        "tuple[str]": "std::vector<std::string>",
        "list[str]": "std::vector<std::string>",
        "tuple[int]": "std::vector<int64_t>",
        "list[int]": "std::vector<int64_t>",
        "tuple[float]": "std::vector<float>",
        "list[float]": "std::vector<float>",
        "tuple[bool]": "std::vector<bool>",
        "list[bool]": "std::vector<bool>",
        "int": "int64_t"
    }
    return type_mappings.get(dtype, dtype)
