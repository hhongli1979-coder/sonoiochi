# Copyright 2021 Huawei Technologies Co., Ltd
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
Convert mobilenetv2 -> centerface_backbone
"""
import os
import argparse
import json
import torch
from mindspore.train.serialization import load_checkpoint, save_checkpoint
from mindspore import Tensor


class CkptAdapter:
    def load(self, ckpt_file_path):
        pass

    def dump(self, *args):
        pass


class TfAdapter(CkptAdapter):
    def load(self, ckpt_file_path):
        pass

    def dump(self, param_dict, output_ckpt_path):
        pass


class MsAdapter(CkptAdapter):
    def load(self, ckpt_file_path):
        """
        Load mindspore model
        """
        param_dict_new = {}
        if os.path.isfile(ckpt_file_path):
            param_dict = load_checkpoint(ckpt_file_path)
            for key, values in param_dict.items():
                param_dict_new[key] = values.asnumpy()
        else:
            assert FileNotFoundError('{} not exists or not a pre-trained file'.format(ckpt_file_path))
            exit(1)
        return param_dict_new

    def dump(self, param_dict, output_ckpt_path):
        param_dict_list = []
        for name, param in param_dict.items():
            param_dict_list.append({"name": name, "data": Tensor(param)})
        save_checkpoint(param_dict_list, output_ckpt_path)


class PtAdapter(CkptAdapter):
    def load(self, pth_file_path):
        """
        Load pytorch model
        """
        state_dict = {}
        if os.path.isfile(pth_file_path):
            state_dict_ = torch.load(pth_file_path, map_location=torch.device('cpu'))
            for k in state_dict_:
                state_dict[k] = state_dict_[k].numpy()
        else:
            assert FileNotFoundError('{} not exists or not a pre-trained file'.format(pth_file_path))
            exit(1)

        return state_dict

    def dump(self, param_dict, output_ckpt_path):
        state_dict = {}
        for k, v in param_dict.items():
            state_dict[k] = torch.from_numpy(v)
        torch.save(state_dict, output_ckpt_path)


class Converter:
    def __init__(self, from_adpt, to_adpt, config_map):
        self.from_adpt = from_adpt
        self.to_adpt = to_adpt
        self.config_map = config_map

    def convert(self, ckpt_file_path, output_ckpt_path):
        param_dict = self.from_adpt.load(ckpt_file_path)
        output_dict = {}
        for key, value in param_dict.items():
            if key in self.config_map:
                key = self.config_map[key]
                output_dict[key] = value

        self.to_adpt.dump(output_dict, output_ckpt_path)


if __name__ == "__main__":
    adpt_map = {
        "ms": MsAdapter(),
        "tf": TfAdapter(),
        "pt": PtAdapter()
    }

    parser = argparse.ArgumentParser(description='checkpoint transfer')
    parser.add_argument("--ckpt_file_path", type=str, default='', help='checkpoint file to be converted')
    parser.add_argument("--output_ckpt_path", type=str, default='./output.ckpt', help='Converted file path')
    parser.add_argument("--config_map", type=str, default='./config_map.json', help='map config json file')
    parser.add_argument("--transfer_option", type=str, default='ms2ms',
                        choices=["ms2ms", "ms2tf", "tf2ms", "pt2ms", "ms2pt"],
                        help="option of transfer, default is ms2ms")
    args_opt = parser.parse_args()

    from_adpt_ = adpt_map[args_opt.transfer_option[:2]]
    to_adpt_ = adpt_map[args_opt.transfer_option[-2:]]

    with open(args_opt.config_map, 'r') as f:
        config_map_ = json.load(f)

    converter = Converter(from_adpt_, to_adpt_, config_map_[args_opt.transfer_option])
    converter.convert(args_opt.ckpt_file_path, args_opt.output_ckpt_path)
