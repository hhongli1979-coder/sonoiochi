import os
import argparse
from .ops_util import OpsUtil


class OpsGenerator(OpsUtil):
    def __init__(self, ops_name, ms_path, ops_type="tbe", aic_path="None", access_mode="910"):
        super(OpsGenerator, self).__init__(ops_name, ms_path, ops_type, aic_path, access_mode)
        self.except_ops = ["Aipp", "AtomicAddrClean", "DynamicAtomicAddrClean",
                           "Eye", "FillV2D", "InplaceAddD", "InplaceSubD",
                           "InplaceUpdateD", "NPUAllocFloatStatus", "TransData"]

    def run_test(self):
        aicore_info, ops_list = self.read_ops_json_and_check()
        for i, ops_name in enumerate(ops_list):
            if ops_name in self.except_ops:
                continue
            print("[INFO] ops num is", i, ops_name)
            self.generate_op_impl_file(ops_name)

    def generate_op_impl_file(self, ops_name=None):
        ops_name = self.ops_name if ops_name == None else ops_name
        ops_info = self.get_ops_info(ops_name)
        # get copyright
        copy_right = self.copyright(self.ops_name + " op")
        # import_text
        import_text = "from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType\n\n"
        # op info base
        op_base = f"{self.ops_name_split}_op_info = TBERegOp(\"{self.ops_name}\")" + "\\\n" + \
                  f"{self.format_blank}.fusion_type(\"ELEMWISE\")" + "\\\n" + \
                  f"{self.format_blank}.async_flag(False)" + "\\\n" + \
                  f"{self.format_blank}.binfile_name(\"{self.ops_name_split}.so\")" + "\\\n" + \
                  f"{self.format_blank}.compute_cost(10)" + "\\\n" + \
                  f"{self.format_blank}.kernel_name(\"{self.ops_name_split}\")" + "\\\n" + \
                  f"{self.format_blank}.partial_flag(True)" + "\\\n"
        ops_op_pattern = self.get_dict_key("op", ops_info, False)
        op_pattern = self.get_dict_key("pattern", ops_op_pattern, False) if ops_op_pattern != "" else ""
        op_base += f"{self.format_blank}.op_pattern(\"{op_pattern}\")" + "\\\n" if op_pattern != "" else ""
        # dynamic shape info
        op_dyshape = f"{self.format_blank}.dynamic_shape(True)" + " \\\n" if "dynamicShapeSupport" in ops_info else ""
        dynamic_compile_static = f"{self.format_blank}.dynamic_compile_static(True)" + " \\\n" \
            if "dynamicCompileStatic" in ops_info else ""

        # op attribute info
        op_attr = ""
        if "attr" in ops_info:
            self.attr_num = 0
            for attr_name in ops_info["attr"]["list"].split(","):
                self.attr_num += 1
                attr_name = attr_name.strip()
                attr_info = ops_info[f"attr_{attr_name}"]
                type = self.get_dict_key("type", attr_info, False)
                defaultValue = self.get_dict_key("defaultValue", attr_info, False)
                paramType = self.get_dict_key("paramType", attr_info)
                value = self.get_dict_key("value", attr_info)
                # format: .attr("ori_image_size", "optional", "listInt", "all") \
                op_attr += f"{self.format_blank}.attr(" + self.quotes(attr_name, ", ") + self.quotes(paramType, ", ") + \
                           self.quotes(type, ", ")
                if defaultValue == "":
                    op_attr += self.quotes(value, ")") + "\\\n"
                else:
                    op_attr += self.quotes(value, ", ") + self.quotes(defaultValue, ")") + "\\\n"

        # op input info
        op_input = ""
        self.input_num = 0
        ops_dtype_format = {}
        while f"input{self.input_num}" in ops_info:
            input_info = ops_info[f"input{self.input_num}"]
            name = self.get_dict_key("name", input_info)
            needCompile = self.get_dict_key("needCompile", input_info, False)
            shape = self.get_dict_key("shape", input_info, False)

            format = self.get_dict_key("format", input_info, False)
            type = self.get_dict_key("dtype", input_info, False)
            if format == "" and type == "":
                type = ["None"]
                format = ["None"]
            else:
                type = ["None"] * len(format) if type == "" else type.split(",")
                format = ["None"] * len(type) if format == "" else format.split(",")
            for i in range(len(type)):
                type[i] = self.special_map(type[i].strip())
                format[i] = self.special_map(format[i].strip())
                ops_dtype_format.setdefault(f"input{self.input_num}", []).append(type[i] + "_" + format[i])

            paramType = self.get_dict_key("paramType", input_info)
            op_input += f"{self.format_blank}.input({self.input_num}, \"{name}\", {needCompile}, " \
                        f"\"{paramType}\", \"{shape}\")" + "\\\n"
            self.input_num += 1

        # op output info
        op_output = ""
        self.output_num = 0
        while f"output{self.output_num}" in ops_info:
            output_info = ops_info[f"output{self.output_num}"]
            name = self.get_dict_key("name", output_info)
            needCompile = self.get_dict_key("needCompile", output_info, False)
            shape = self.get_dict_key("shape", output_info, False)

            format = self.get_dict_key("format", output_info, False)
            type = self.get_dict_key("dtype", output_info, False)
            if format == "" and type == "":
                type = ["None"]
                format = ["None"]
            else:
                type = ["None"] * len(format) if type == "" else type.split(",")
                format = ["None"] * len(type) if format == "" else format.split(",")
            for i in range(len(type)):
                type[i] = self.special_map(type[i].strip())
                format[i] = self.special_map(format[i].strip())
                ops_dtype_format.setdefault(f"output{self.output_num}", []).append(type[i] + "_" + format[i])

            paramType = self.get_dict_key("paramType", output_info)
            op_output += f"{self.format_blank}.output({self.output_num}, \"{name}\", {needCompile}, " \
                         f"\"{paramType}\", \"{shape}\")" + "\\\n"
            self.output_num += 1

        # op dtype and format info
        dtype_format_info = ""
        # format: .dtype_format(DataType.F32_5HD, DataType.I32_Default, DataType.F32_5HD)
        data_dtype_num = int(len(ops_dtype_format["input0"]))
        for i in range(data_dtype_num):
            df_info = f"{self.format_blank}.dtype_format("
            for j, dtype_format in enumerate(ops_dtype_format.items()):
                ms_dtype_format = self.get_dict_key(dtype_format[1][i], self.dtype_map)
                if j == len(ops_dtype_format) - 1:
                    df_info += f"DataType.{ms_dtype_format}"
                else:
                    df_info += f"DataType.{ms_dtype_format}, "
            df_info += ") \\"
            dtype_format_info += df_info + "\n"

        get_op_info = f"{self.format_blank}.get_op_info()\n\n\n"
        # op register
        op_info_register = f"@op_info_register({self.ops_name_split}_op_info)\n" + \
                           f"def _{self.ops_name_split}_op_info_tbe():\n" + \
                           f"{self.format_blank}\"\"\"{self.ops_name} TBE register\"\"\"\n" + \
                           f"{self.format_blank}return\n"

        impl_info = copy_right + import_text + op_base + op_dyshape + dynamic_compile_static + op_attr + \
                    op_input + op_output + dtype_format_info + get_op_info + op_info_register
        regs_file = os.path.join(self.file_tree["op_impl"], self.ops_name_split + ".py")
        # print(INFO] impl_info)
        # print([INFO] regs_file)
        self.write_to_file(regs_file, impl_info)
        return True

    def insert_op_impl_init(self):
        op_impl_init_path = os.path.join(self.file_tree["op_impl"], "__init__.py")
        # format: from .expm1_ds import _expm1_ds_tbe
        init_info = f"from .{self.ops_name_split} import _{self.ops_name_split}_op_info_tbe" + "\n"
        init_context, info_status = self.read_file(op_impl_init_path, init_info)
        if not info_status:
            self.write_to_file(op_impl_init_path, init_info, "a+", overwrite=True)
            return True
        print(f"[WARNING] '{self.ops_name_split}' have existed in '{op_impl_init_path}'")
        return False

    def register_ops(self, ops_name=None):
        ops_name = self.ops_name if ops_name is None else ops_name
        if ops_name in self.except_ops:
            exit(f"[ERROR] Current not support operation: {self.except_ops}")
        self.generate_op_impl_file()
        self.insert_op_impl_init()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='preprocess operator access')
    parser.add_argument('--ops_name', type=str, help='Operation name.')
    parser.add_argument('--aic_path', type=str, default="None", help='The json path of operation.')
    parser.add_argument('--ms_path', type=str, default="None", help='The absolute path of MindSpore.')
    parser.add_argument('--access_mode', type=str, choices=["910", "310"], default="910",
                        help='The backend of operation.')
    parser.add_argument('--ops_type', type=str, choices=["tbe", "aicpu", "cpu", "gpu"],
                        default="tbe", help='The type of operation.')
    args = parser.parse_args()

    ops_name = "RoiExtractor"
    aic_path = "aic-ascend310-ops-info.json"
    access_mode = "310"
    ms_path = "None"
    ops_type = "tbe"

    ops_util = OpsGenerator(ops_name=ops_name, ms_path=ms_path, ops_type=ops_type,
                            aic_path=aic_path, access_mode=access_mode)
    ops_util.register_ops()
    ops_util.check()
