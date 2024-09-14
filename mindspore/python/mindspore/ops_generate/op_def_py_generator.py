import os
import re

import gen_constants as K
import gen_utils

# refactored
from op_proto import OpProto, OpArg
import template
from template import Template

from base_generator import BaseGenerator


class OpDefPyGenerator(BaseGenerator):
    def __init__(self):
        self.op_prim_class_define_template = template.OP_PRIM_CLASS_DEFINE_TEMPLATE

    def generate(self, work_path, op_protos: list[OpProto], doc_dict, file_pre):
        """
        :param work_path:
        :param op_protos:
        :param doc_dict:
        :param file_pre:
        :return:
        """
        gen_py = "\n"
        for op_proto in op_protos:
            if op_proto.op_function.disable:
                continue

            class_name = op_proto.op_class.name
            func_name = op_proto.op_function.name
            op_args = op_proto.op_args
            func_args, prim_call_args, prim_init_args = self._get_op_args(op_args)

            function_code = "\n"
            description = gen_utils.get_op_description(op_proto.op_name, doc_dict)
            func_formal_param = ", ".join(arg_name for arg_name in func_args)
            op_prim_input_args = ", ".join(arg_name for arg_name in prim_call_args)
            if prim_init_args:
                if op_proto.op_dispatch and op_proto.op_dispatch.enable:
                    func_impl_input_args = ", ".join(op_args.arg_name for op_args in op_args)
                    function_code += f"def {func_name}({func_formal_param}):\n"
                    function_code += f"{description}"
                    function_code += f"    return {op_proto.op_name}_impl({func_impl_input_args})\n"
                else:
                    cache_prim_input_args = ", ".join(arg_name for arg_name in prim_init_args)
                    function_code += f"def {func_name}({func_formal_param}):\n"
                    function_code += f"{description}"
                    function_code += f"    {op_proto.op_name}_op = _get_cache_prim({class_name})({cache_prim_input_args})\n"
                    function_code += f"    return {op_proto.op_name}_op({op_prim_input_args})\n"
            else:
                if op_proto.op_class and op_proto.op_class.disable:
                    gen_py += f"{op_proto.op_name}_op={class_name}()\n"
                function_code += f"def {func_name}({func_formal_param}):\n"
                function_code += f"{description}"
                function_code += f"    return {op_proto.op_name}_op({op_prim_input_args})\n"

            gen_py += function_code
            gen_py += "\n"

        res_str = template.PY_LICENCE_STR + template.OPS_PY_DEF_HEADER + gen_py[:-len(template.NEW_LINE)]
        save_path = os.path.join(work_path, K.PY_AUTO_GEN_PATH)
        file_name = f"{file_pre}_ops_def.py"
        gen_utils.save_file(save_path, file_name, res_str)

    def _get_op_args(self, op_args: list[OpArg]):
        func_args = []
        prim_init_args = []
        prim_call_args = []
        for op_arg in op_args:
            # step1: Process function args.
            if op_arg.default is None:
                func_args.append(f"""{op_arg.arg_name}""")
            else:
                func_args.append(f"""{op_arg.arg_name}={op_arg.default}""")

            # step2: Process primitive object init args.
            if op_arg.is_prim_init:
                prim_init_args.append(op_arg.arg_name)
            # step3: Process primitive object call args.
            else:
                prim_call_args.append(op_arg.arg_name)
        return func_args, prim_call_args, prim_init_args


