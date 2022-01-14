import os
import re
import json
import datetime
from mindspore.python.mindspore.ops.op_info_register import DataType


class OpsUtil:
    def __init__(self, ops_name, ms_path, ops_type="tbe", aic_path="None", access_mode="910"):
        current_path = os.path.abspath(os.path.dirname(__file__))
        up_path = os.path.abspath(os.path.join(os.getcwd(), "../"))
        project_root = os.path.abspath(os.path.join(os.getcwd(), "../../../.."))
        self.ms_path = project_root if ms_path == "None" else ms_path
        self.file_tree = {"910": "/usr/local/Ascend/opp/op_impl/built-in/ai_core/tbe/config/"
                                 "ascend910/aic-ascend910-ops-info.json",
                          "310": "/usr/local/Ascend/opp/op_impl/built-in/ai_core/tbe/config/"
                                 "ascend310/aic-ascend310-ops-info.json",
                          "op_impl": os.path.join(self.ms_path, "mindspore/python/mindspore/ops/_op_impl/", ops_type),
                          "read_me": os.path.join(up_path, "readme.txt")}
        if aic_path == "None" and access_mode == "910":
            self.aic_path = self.file_tree["910"]
        elif aic_path == "None" and access_mode == "310":
            self.aic_path = self.file_tree["310"]
        else:
            self.aic_path = aic_path
        self.ops_name = ops_name
        self.ops_name_split = '_'.join(re.findall('[A-Z][^A-Z]*', ops_name)).lower()
        today = datetime.datetime.today()
        self.year = today.year
        self.get_ops_info(self.ops_name)
        self.dtype_map = self.trans_datatype_to_dict()
        self.special_map_dict = {"FRACTAL_Z": "FracZ", "ND": "DefaultFormat", "bfloat16": "float16",
                                 "float": "float32", "double": "float64"}
        add_map = {"None_None": "None_None", "int8_NDC1HWC0": "I8_NDC1HWC0", "uint8_NDC1HWC0": "U8_NDC1HWC0",
                   "int32_NDC1HWC0": "I32_NDC1HWC0", "uint32_NDC1HWC0": "U32_NDC1HWC0",
                   "int32_FRACTAL_Z_3D": "I32_FRACTAL_Z_3D", "uint32_FRACTAL_Z_3D": "I32_FRACTAL_Z_3D"}
        self.dtype_map.update(add_map)
        self.format_blank = " " * 4

    def read_ops_json_and_check(self):
        with open(self.aic_path, 'r') as load_f:
            aicore_json = json.load(load_f)
        ops_list = list(aicore_json.keys())
        if self.ops_name not in ops_list:
            raise ValueError(f"Operations {self.ops_name} info not in file {self.aic_path}")
        return aicore_json, ops_list

    def get_ops_info(self, ops_name):
        aicore_info, _ = self.read_ops_json_and_check()
        ops_info = aicore_info[ops_name]
        ops_info[ops_name] = ops_name
        return ops_info

    def get_dict_key(self, key_info, dict_info, need_error=True):
        special_key = {"needCompile": False, "shape": "all"}
        if key_info in dict_info:
            return dict_info[key_info]
        if key_info in special_key:
            return special_key[key_info]
        if need_error:
            raise ValueError(f"{key_info} not in {dict_info}")
        return ""

    def trans_datatype_to_dict(self):
        dtype_map = {}
        for class_atr in dir(DataType):
            if class_atr.startswith("__"):
                continue
            df_list = []
            data_format = getattr(DataType, class_atr)
            for df in data_format:
                df = "None" if df == "" else df
                df_list.append(df.strip())
            json_ops_dtype_format = "_".join(df_list)
            dtype_map[json_ops_dtype_format] = class_atr
        return dtype_map

    def special_map(self, special_key):
        if special_key in self.special_map_dict:
            return self.get_dict_key(special_key, self.special_map_dict)
        return special_key

    def quotes(self, context, end=""):
        return "\"" + str(context) + "\"" + str(end)

    def write_to_file(self, filename, info, mode="w+", overwrite=False):
        if os.path.exists(filename):
            if overwrite:
                with open(filename, mode) as f:
                    f.write(info)
                print(f"[WARNING] Overwrite to {filename} success")
                return True
            print(f"[WARNING] {filename} have existed")
            return False
        else:
            with open(filename, mode) as f:
                f.write(info)
            print(f"[INFO] Write to {filename} success")

    def read_file(self, filename, info=None, mode="r+"):
        with open(filename, mode) as f:
            # return text list
            context = f.readlines()
        # print(f"[INFO] Read {filename} success")
        if info is not None:
            return context, info in context
        return context, False

    def get_input(self, tip, dtype="string"):
        in_message = input(tip)
        if dtype == "string":
            in_message = str(in_message)
        return in_message

    def input_yn(self, tip=None, repeat=True, n_quit=False):
        tip = "input y/yes to continue, n/no to pass/quit: " if tip is None else tip
        in_message = self.get_input(tip)
        in_message = in_message.lower()
        if in_message not in ("y", "yes", "n", "no"):
            if repeat:
                return self.input_yn(tip, repeat, n_quit)
            if n_quit or not repeat:
                exit("Precess complete")
        elif in_message in ("y", "yes"):
            return True
        return False

    def print_json(self, dict_info):
        json_info = json.dumps(dict_info, sort_keys=True, indent=4, separators=(',', ':'))
        print("[INFO] json format:\n", json_info)

    def check(self, ops_name=None):
        ops_name = self.ops_name if ops_name is None else ops_name
        ops_info = self.get_ops_info(ops_name)
        self.print_json(ops_info)

    def copyright(self, comment):
        copy_right = f"# Copyright {self.year} Huawei Technologies Co., Ltd\n#\n" + \
                     f"# Licensed under the Apache License, Version 2.0 (the \"License\");\n" + \
                     f"# you may not use this file except in compliance with the License.\n" + \
                     f"# You may obtain a copy of the License at\n" + \
                     f"#\n" + \
                     f"# http://www.apache.org/licenses/LICENSE-2.0\n" + \
                     f"#\n" + \
                     f"# Unless required by applicable law or agreed to in writing, software\n" + \
                     f"# distributed under the License is distributed on an \"AS IS\" BASIS,\n" + \
                     f"# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n" + \
                     f"# See the License for the specific language governing permissions and\n" + \
                     f"# limitations under the License.\n" + \
                     f"# ============================================================================\n\n" + \
                     f"\"\"\"{comment}\"\"\"\n"
        return copy_right

    def copyright_templ(self, comment):
        read_me_path = self.file_tree["read_me"]
        copy_right_txt, _ = self.read_file(read_me_path)
        copy_right = []
        for cr in copy_right_txt:
            if "@{mark1}" in cr:
                cr.replace("@{mark1}", str(self.year))
            if "@{mark2}" in cr:
                cr.replace("@{mark1}", str(comment))
            copy_right.append(cr)
        return copy_right