import os

import gen_constants as K
import gen_utils
import pyboost_utils

# refactored
from op_proto import OpProto
import template

from base_generator import BaseGenerator
from gen_aclnn_implement import gen_aclnn_kernel


class AclnnKernelRegisterAutoCcGenerator(BaseGenerator):
    def __init__(self):
        self.aclnn_reg_code_template = template.Template(K.ACLNN_REG_CODE)

    def generate(self, work_path, yaml_str):
        """
        :param work_path:
        :param op_protos:
        :return:
        """
        aclnn_reg_code = []
        for operator_name, operator_data in yaml_str.items():
            if isinstance(operator_data, list):
                for operator_item in operator_data:
                    gen_aclnn_reg_code = generate_aclnn_reg_code(operator_item.get("function").get("name"), operator_item)
                    if gen_aclnn_reg_code:
                        aclnn_reg_code.append(gen_aclnn_reg_code)
            else:
                gen_aclnn_reg_code = generate_aclnn_reg_code(operator_name, operator_data)
                if gen_aclnn_reg_code:
                    aclnn_reg_code.append(gen_aclnn_reg_code)

        reg_code = self.aclnn_reg_code_template.replace(ops_gen_kernel_path=K.MS_OPS_KERNEL_PATH,
                                                        aclnn_reg_code=aclnn_reg_code)
        res_str = template.CC_LICENSE_STR + reg_code

        save_path = os.path.join(work_path, f"{K.MS_OPS_KERNEL_PATH}/ascend/opapi/")
        file_name = "aclnn_kernel_register_auto.cc"
        gen_utils.save_file(save_path, file_name, res_str)


def generate_aclnn_reg_code(operator_name, operator_data):
    """generate aclnn register code"""
    dispatch = operator_data.get("dispatch")
    if not dispatch or not dispatch.get("enable"):
        return None
    Ascend = dispatch.get("Ascend")
    if Ascend is not None:  # KernelMod is provided by yaml, don't auto generate it.
        return None
    _, _, none_tensor_exist = pyboost_utils.get_dtypes(operator_data)
    if none_tensor_exist:
        gen_aclnn_kernel(operator_name, operator_data, auto=True)
        return None
    class_name = ''.join(word.capitalize() for word in operator_name.split('_'))
    op_class = operator_data.get("class")
    if op_class and op_class.get("name") is not None:
        class_name = op_class.get("name")
    inputs_outputs_num = len(operator_data.get("args")) + len(operator_data.get("returns"))
    aclnn_name = pyboost_utils.AclnnUtils.get_aclnn_interface(class_name)
    return f"MS_ACLNN_COMMON_KERNEL_FACTORY_REG({class_name}, {aclnn_name}, {inputs_outputs_num});\n"
