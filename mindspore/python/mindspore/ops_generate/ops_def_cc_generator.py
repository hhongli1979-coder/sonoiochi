import os
import re

import gen_constants as K
import gen_utils

# refactored
from op_proto import OpProto
import template

from base_generator import BaseGenerator


class OpsDefCcGenerator(BaseGenerator):
    def __init__(self):
        self.include_template = template.Template("""#include "${path}/${operator_name}.h\"\n""")
        self.OP_PROTO_TEMPLATE = template.OP_PROTO_TEMPLATE
        self.CC_OPS_DEF_TEMPLATE = template.Template(K.CC_OPS_DEF)

    def generate(self, work_path, op_protos: list[OpProto]):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        gen_cc_code = ""
        gen_include = ""

        for op_proto in op_protos:
            operator_name = op_proto.op_name
            gen_include += self.include_template.replace(path=K.MS_OPS_FUNC_IMPL_PATH, operator_name=operator_name)

            # process input
            args_dict, cc_index_str, input_args_str = process_input_args(op_proto)

            # Process outputs.
            return_args_str = get_cc_op_def_return(args_dict, op_proto)

            class_name = op_proto.op_class.name
            inputs_args = self.process_args(op_proto.op_args)
            signature_code = generate_cc_op_signature(op_proto.op_args_signature, inputs_args)
            enable_dispatch = "true" if op_proto.op_dispatch and op_proto.op_dispatch.enable else "false"
            is_view = "true" if op_proto.op_view else "false"
            op_def_cc = self.OP_PROTO_TEMPLATE.replace(class_name=class_name, input_args=input_args_str,
                                                       return_args=return_args_str, signatures=signature_code,
                                                       indexes=cc_index_str,
                                                       enable_dispatch=enable_dispatch,
                                                       is_view=is_view)
            gen_cc_code += op_def_cc
            if op_proto.op_view:
                view_op_def = op_def_cc.replace(class_name, class_name + "View")
                gen_cc_code += view_op_def

        cc_ops_def = self.CC_OPS_DEF_TEMPLATE.replace(auto_generate_path=K.MS_OP_DEF_AUTO_GENERATE_PATH,
                                                      gen_include=gen_include,
                                                      gen_cc_code=gen_cc_code)

        save_path = os.path.join(work_path, K.MS_OP_DEF_AUTO_GENERATE_PATH)
        file_name = "gen_ops_def.cc"
        ops_def_cc_file_str = template.CC_LICENSE_STR + cc_ops_def
        gen_utils.save_file(save_path, file_name, ops_def_cc_file_str)

    def process_args(self, op_args):
        inputs_name = []
        for arg in op_args:
            if not arg.is_prim_init:
                inputs_name.append(arg.arg_name)
        return inputs_name


def process_input_args(op_proto: OpProto):
    cc_index_str = ''
    input_args_str = ''
    args_dict = {}
    op_args = op_proto.op_args
    for i, op_arg in enumerate(op_args):
        arg_name = op_arg.arg_name
        args_dict[arg_name] = i
        cc_index_str += f"""{{"{arg_name}", {i}}},\n"""
        dtype = op_arg.arg_dtype
        cc_dtype_str = gen_utils.convert_dtype_str(dtype)

        is_prim_init = 1 if op_arg.is_prim_init else 0
        arg_handler_str = op_arg.arg_handler

        type_cast = op_arg.type_cast
        type_cast_str = "" if type_cast is None else \
            ", ".join('DT_' + type.replace('[', '_').replace(']', '').upper() for type in type_cast)

        # default: None is regarded as an optional argument.
        is_optional_str = "true" if op_arg.default == "None" else "false"

        input_args_str += f"""\n    {{/*.arg_name_=*/"{arg_name}", /*.arg_dtype_=*/{cc_dtype_str}, """ + \
                          f"""/*.as_init_arg_=*/{is_prim_init}, /*.arg_handler_=*/"{arg_handler_str}", """ + \
                          f"""/*.cast_dtype_ =*/{{{type_cast_str}}}, /*.is_optional_=*/{is_optional_str}}},"""
    return args_dict, cc_index_str, input_args_str


def get_cc_op_def_return(args_dict, op_proto: OpProto):
    return_args_str = ''
    returns = op_proto.op_returns
    for return_item in returns:
        return_name = return_item.arg_name
        return_dtype = return_item.arg_dtype
        ref_name = return_item.inplace
        ref_index_str = args_dict.get(ref_name) if ref_name else -1
        cc_return_type_str = 'DT_' + return_dtype.replace('[', '_').replace(']', '').upper()
        return_args_str += f"""{{/*.arg_name_=*/"{return_name}", /*.arg_dtype_=*/{cc_return_type_str},
            /*.inplace_input_index_=*/{ref_index_str}}},\n"""
    return return_args_str


def generate_cc_op_signature(args_signature, args_name):
    """
    generate signatures on in cc file
    :param args_signature:
    :param args_name:
    :return:
    """
    if args_signature is None:
        return ''
    signature_code = ''

    # Init rw.
    read_list, ref_list, write_list = gen_utils.init_args_signature_rw(args_signature)

    # Init dtype group.
    same_dtype_groups, _ = gen_utils.get_same_dtype_groups(args_signature, args_name)
    for arg_name in args_name:
        enum_rw = signature_get_rw_label_cc(arg_name, write_list, read_list, ref_list)
        enum_dtype = signature_get_enum_dtype_cc(same_dtype_groups.get(arg_name))
        signature = f"""Signature("{arg_name}", {enum_rw}, """ \
                    f"""         SignatureEnumKind::kKindPositionalKeyword, nullptr, {enum_dtype}),\n """
        signature_code += signature
    return signature_code


def signature_get_rw_label_cc(rw_op_name, write_list, read_list, ref_list):
    """
    Generate cc signature rw code using a dictionary to map operation names to their corresponding enum values.
    """
    # Define a dictionary mapping operation names to their corresponding RW labels
    rw_label_map = {
        'kRWWrite': write_list,
        'kRWRead': read_list,
        'kRWRef': ref_list
    }

    # Initialize with the default label
    rw_label = 'kRWDefault'

    # Check each list to see if the operation name matches and update the label if it does
    for label, names in rw_label_map.items():
        if rw_op_name in names:
            rw_label = label
            break  # Exit the loop once a match is found

    return f'SignatureEnumRW::{rw_label}'


def signature_get_enum_dtype_cc(index):
    """
    Generate cc enum dtype code
    """
    enum_type = 'SignatureEnumDType::'
    type_map = {0: 'kDType',
                1: 'kDType1',
                2: 'kDType2',
                3: 'kDType3',
                4: 'kDType4',
                5: 'kDType5',
                6: 'kDType6',
                7: 'kDType7',
                8: 'kDType8',
                9: 'kDType9'}
    if index in type_map:
        return enum_type + type_map[index]
    return enum_type + 'kDTypeEmptyDefaultValue'
