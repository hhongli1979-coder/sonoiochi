import os

import gen_constants as K
import gen_utils
import pyboost_utils

# refactored
from op_proto import OpProto
import template

from base_generator import BaseGenerator


class CppCreatePrimInstanceHelperGenerator(BaseGenerator):
    def __init__(self):
        self.op_labels_template = template.op_labels_template
        self.op_args_default_value_template = template.arg_default_value
        self.op_label_template = template.Template("""    "$op_name": {$op_label_body},\n""")
        self.op_arg_default_value_template = template.Template("""    "$op_name": {$op_arg_default_value},\n""")

    def generate(self, work_path, op_protos: list[OpProto]):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        py_arg_default = self.generate_op_arg_default_value(op_protos)
        py_labels = self.generate_op_labels(op_protos)
        res_str = (template.PY_LICENCE_STR + py_arg_default + py_labels)

        save_path = os.path.join(work_path, K.PY_AUTO_GEN_PATH)
        file_name = "cpp_create_prim_instance_helper.py"
        gen_utils.save_file(save_path, file_name, res_str)

    def generate_op_labels(self, op_protos: list[OpProto]):
        """
        Generate python labels
        """
        gen_label_list = []
        for op_proto in op_protos:
            labels = op_proto.op_labels
            if labels is not None:
                op_name = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
                op_label_list = [f"\"{name}\": {value}" for name, value in labels.items()]
                gen_label_list.append(self.op_label_template.replace(op_name=op_name, op_label_body=op_label_list))

        return self.op_labels_template.replace(gen_label_py=gen_label_list)

    def generate_op_arg_default_value(self, op_protos: list[OpProto]):
        """
        Generate python default value.
        """
        gen_default_list = []
        for op_proto in op_protos:
            arg_default_dict = {}
            for op_arg in op_proto.op_args:
                arg_default = op_arg.default
                if arg_default is not None:
                    arg_default_dict[op_arg.arg_name] = arg_default
            if arg_default_dict:
                op_name = pyboost_utils.get_op_name(op_proto.op_name, op_proto.op_class.name)
                arg_default_list = [f"\"{key}\": {value}" for key, value in arg_default_dict.items()]
                gen_default_list.append(self.op_arg_default_value_template.replace(op_name=op_name,
                                                                                   op_arg_default_value=arg_default_list))

        return self.op_args_default_value_template.replace(gen_default_py=gen_default_list)
