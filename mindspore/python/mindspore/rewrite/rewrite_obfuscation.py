# Copyright 2023 Huawei Technologies Co., Ltd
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
"""obfuscate network based on rewrite interfaces."""
import secrets
from pathlib import Path
import os
import numpy as np

from mindspore.common.api import _generate_branch_control_input
from mindspore import Tensor
from mindspore import ops, nn
from mindspore import load_checkpoint, save_checkpoint, export
from mindspore._c_expression import load_mindir, _encrypt, _decrypt, _is_cipher_file, dynamic_obfuscate_mindir
from mindspore import log as logger

from ..train.serialization import _check_param_type, _check_obfuscate_params
from ..ops.operations._opaque_predicate_registry import add_opaque_predicate, clean_funcs

from .api.symbol_tree import SymbolTree, Node
from .api.node_type import NodeType
from .api.tree_node_helper import TreeNodeHelper
from .api.scoped_value import ScopedValue


def obfuscate_model(obf_config, **kwargs):
    """
    Obfuscate a model of MindIR format. Obfuscation means changing the struct of a network without affecting its
    predict correctness. The obfuscated model can prevent attackers from stealing the model.

    Args:
        obf_config (dict): obfuscation config.

            - type (str): The type of obfuscation, only 'dynamic' is supported until now.
            - original_model_path (str): The path of MindIR format model that need to be obfuscated. If the original
              model is encrypted, then enc_key and enc_mode should be provided.
            - save_model_path (str): The path to save the obfuscated model.
            - model_inputs (list(Tensor)): The inputs of the original model, the values of Tensor can be random, which
              is the same as using :func:`mindspore.export`.
            - obf_ratio (Union(float, str)): The ratio of nodes in original model that would be obfuscated. `obf_ratio`
              should be in range of (0, 1] or in ["small", "medium", "large"].
            - customized_func (function): A python function used for customized function mode, which used for control
              the switch branch of obfuscation structure. The outputs of customized_func should be boolean. This
              function needs to ensure that its result is constant for any input. Users can refer to opaque
              predicates. If customized_func is set, then it should be passed to :func:`mindspore.load` interface
              when loading obfuscated model.
            - obf_random_seed (int): The random seed used for determine the distribution of confusion branches and the
              weight confusion coefficient, which should be in (0, 9223372036854775807]. If `obf_random_seed` is set,
              then it should be passed to :class:`nn.GraphCell()` interface when loading obfuscated model. It should be
              noted that at least one of `customized_func` or `obf_random_seed` should be set, and the latter mode
              would be applied if both of them are set.

        kwargs (dict): Configuration options dictionary.

            - enc_key (bytes): Byte type key used for encryption. The valid length is 16, 24, or 32.
            - enc_mode (str): Specifies the encryption mode, to take effect when dec_key is set.
              Option: 'AES-GCM' | 'AES-CBC' | 'SM4-CBC'. Default: 'AES-GCM'.

    Raises:
        TypeError: If `obf_config` is not a dict.
        ValueError: If `enc_key` is passed and `enc_mode` is not in ["AES-GCM", "AES-CBC", "SM4-CBC"].
        ValueError: If `original_model_path` is not provided in `obf_config`.
        ValueError: If the model saved in `original_model_path` has been obfuscated.
        ValueError: If `save_model_path` is not provided in `obf_config`.
        ValueError: If `obf_ratio` is not provided in `obf_config`.
        ValueError: If both `customized_func` and `obf_random_seed` are not provided in `obf_config`.
        ValueError: If `obf_random_seed` is not in (0, 9223372036854775807].
        ValueError: If `original_model_path` is not exist or `original_model_path` is not end with '.mindir'.

    Examples:
        >>> import mindspore as ms
        >>> import mindspore.nn as nn
        >>> obf_config = {'original_model_path': "./net.mindir",
        ...          'save_model_path': "./obf_net",
        ...          'model_inputs': [input1, ],
        ...          'obf_ratio': 0.1, 'obf_random_seed': 173262358423}
        >>> ms.obfuscate_model(obf_config)
        >>> obf_func = ms.load("obf_net.mindir")
        >>> obf_net = nn.GraphCell(obf_func, obf_random_seed=173262358423)
        >>> print(obf_net(input1).asnumpy())
    """
    if not isinstance(obf_config, dict):
        raise TypeError("'obf_config' must be a dict, but got {}.".format(type(obf_config)))
    # obfuscate nn.Cell network
    if 'nn_cell_obf_params' in obf_config:
        return _obfuscate_nn_model(obf_config['nn_cell_obf_params'], **kwargs)

    # obfuscate MindIR model
    file_path = _check_param_type(obf_config, "original_model_path", str, True)
    if not file_path.endswith(".mindir"):
        raise ValueError("For 'obfuscate_model', the argument 'file_path'(MindIR file) should end with '.mindir', "
                         "please input the correct 'file_path'.")
    if not os.path.exists(file_path):
        raise ValueError("For 'obfuscate_model', the argument 'file_path'(MindIR file) does not exist, "
                         "please check whether the 'file_path' is correct.")
    saved_path = _check_param_type(obf_config, "save_model_path", str, True)
    model_inputs = _check_param_type(obf_config, "model_inputs", list, True)
    for item in model_inputs:
        if not isinstance(item, Tensor):
            raise TypeError("The item in 'model_inputs' must be Tensor, but got {}.".format(type(item)))
        if -1 in item.shape:
            raise ValueError(
                "Dynamic shape input is not supported now, but got the shape of inputs: {}.".format(item.shape))
    obf_ratio, customized_funcs, obf_random_seed = _check_obfuscate_params(obf_config)
    if customized_funcs and obf_random_seed > 0:
        logger.warning("Although 'customized_func' and 'obf_random_seed' are set, the 'obf_random_seed' mode would be"
                       " applied, remember to set 'obf_random_seed' when loading obfuscated model.")

    if obf_random_seed == 0:  # apply customized_func mode
        clean_funcs()
        for func in customized_funcs:
            add_opaque_predicate(func.__name__, func)
        branch_control_input = 0
    else:  # apply password mode
        branch_control_input = _generate_branch_control_input(obf_random_seed)

    if 'enc_key' in kwargs.keys():
        enc_key = Validator.check_isinstance('enc_key', kwargs.get('enc_key'), bytes)
        enc_mode = "AES-GCM"
        if 'enc_mode' in kwargs.keys():
            enc_mode = Validator.check_isinstance('enc_mode', kwargs.get('enc_mode'), str)
            if enc_mode not in ["AES-GCM", "AES-CBC", "SM4-CBC"]:
                raise ValueError(
                    "Only MindIR files that encrypted with 'AES-GCM', 'AES-CBC' or 'SM4-CBC' is supported for"
                    "obfuscate_model(), but got {}.".format(enc_mode))
        obf_graph = dynamic_obfuscate_mindir(file_name=file_path, obf_ratio=obf_ratio,
                                             branch_control_input=branch_control_input, dec_key=enc_key,
                                             key_len=len(enc_key),
                                             dec_mode=enc_mode)
    else:
        obf_graph = dynamic_obfuscate_mindir(file_name=file_path, obf_ratio=obf_ratio,
                                             branch_control_input=branch_control_input)

    obf_net = nn.GraphCell(obf_graph)
    if obf_random_seed != 0:
        append_y_tensor = Tensor(np.ones((1, 1)).astype(np.int32))
        model_inputs += [append_y_tensor,]
    export(obf_net, *model_inputs, file_name=saved_path, file_format="MINDIR", **kwargs)


def _obfuscate_nn_model(obf_config, **kwargs):
    if 'task' in obf_config:
        obf_task = obf_config['task']
    else:
        raise ValueError("nn_cell_obf_params must contains 'task'.")
    if obf_task not in ['obfuscate_ckpt', 'get_obf_network']:
        raise ValueError("'task' of nn_cell_obf_params can only be 'obfuscate_ckpt' or 'get_obf_network', but got ")
    if 'target_modules' not in obf_config:
        raise ValueError("nn_cell_obf_params must contains 'target_modules'.")
    if obf_task == 'obfuscate_ckpt':
        _obfuscate_ckpt(obf_config, **kwargs)
        return None
    else:
        target_modules = obf_config['target_modules']
        if 'target_network' not in kwargs.keys():
            raise ValueError("kwargs must contains 'target_network' if nn_cell_obf_params is set.")
        target_network = kwargs.get('target_network')
        path_list = target_modules[0]
        path_len = len(path_list)
        target_list = []
        for _ in range(path_len):
            target_list.append([])
        target_list.append([target_modules[1]])
        return _obfuscate_network(target_network, path_list, target_list)


def _obfuscate_ckpt(obf_config, **kwargs):
    target_modules = obf_config['target_modules']
    if 'original_ckpt_path_list' not in obf_config:
        raise ValueError("obf_config must contains 'original_ckpt_path_list'.")
    original_ckpt_path_list = obf_config['original_ckpt_path_list']
    if 'obf_ckpt_saved_path' in obf_config:
        obf_ckpt_saved_path = obf_config['obf_ckpt_saved_path']
        if not Path(obf_ckpt_saved_path).is_dir():
            raise ValueError("obf_ckpt_saved_path must be directory path.")
    else:
        obf_ckpt_saved_path = './'
    if 'obf_ratios_saved_path' in obf_config:
        obf_ratios_saved_path = obf_config['obf_ratios_saved_path']
        if not Path(obf_ratios_saved_path).is_dir():
            raise ValueError("obf_ratios_saved_path must be directory path.")
    else:
        obf_ratios_saved_path = './'
    ckpt_files = []
    for item in original_ckpt_path_list:
        if not os.path.exists(item):
            raise ValueError("{} is not exist, please check the file path.".format(item))
        if Path(item).is_dir():
            files = os.listdir(item)
            ckpt_files.extend(files)
        else:
            ckpt_files.append(item)
    # temp, need to modify
    secrets_generator = secrets.SystemRandom()
    obf_ratios = []
    number_of_ratios = 3
    for _ in range(number_of_ratios):
        secure_float = secrets_generator.uniform(0.01, 100)
        obf_ratios.append(secure_float)
    np.save(obf_ratios_saved_path + 'obf_ratios.npy', np.array(obf_ratios))
    for ckpt_file in ckpt_files:
        ckpt_param = load_checkpoint(ckpt_file)
        for item in ckpt_param:
            if 'dense1' in item:
                ckpt_param[item].set_data(ckpt_param[item].value() / obf_ratios[0])
            if 'dense2' in item:
                ckpt_param[item].set_data(ckpt_param[item].value() / obf_ratios[1])
            if 'dense3' in item:
                ckpt_param[item].set_data(ckpt_param[item].value() / obf_ratios[2])
        obf_param_list = []
        for item in ckpt_param:
            obf_param_list.append({'name': item, 'data': ckpt_param[item]})
        ckpt_file_name = ckpt_file.split('/')[-1]
        obf_ckpt_file_name = ckpt_file_name.split('.')[0] + '_obf' + '.ckpt'
        save_checkpoint(obf_param_list, obf_ckpt_saved_path + obf_ckpt_file_name)


def _obfuscate_network(model, path_list, target_list):
    def _insert_input(stree: SymbolTree, arg_name: str = 'y_obf'):
        last_input = None
        for node in stree.nodes():
            if node.get_node_type() == NodeType.Input:
                last_input = node

        position = stree.after(last_input)
        new_input_node = last_input.create_input(arg_name)
        stree.insert(position, new_input_node)
        return new_input_node

    def _insert_mul(stree: SymbolTree, node: Node, index: int):
        arg_list = node.get_targets().copy()
        input_y_node = stree.get_node("input_y_obf")
        v: str = input_y_node.get_targets()[0].value
        sv: ScopedValue = ScopedValue.create_naming_value(v + f'[{index}]')
        arg_list.append(sv)
        target_list = node.get_targets().copy()
        new_mul_node = node.create_call_cell(cell=ops.Mul(), targets=target_list, args=arg_list, name='mul')
        position = stree.after(node)
        stree.insert(position, new_mul_node)

    def _insert_mul_by_name(stree: SymbolTree, after_name_list: list):
        index = 0
        for node in stree.nodes():
            for after_name in after_name_list:
                if node.get_name() == after_name:
                    _insert_mul(stree, node, index)
                    index += 1

    def _update_subnet(stree: SymbolTree, substree: SymbolTree, subnode: Node):
        new_net = substree.get_network()
        input_y_node = substree.get_node("input_y_obf")
        arg_list = subnode.get_args().copy()
        v: str = input_y_node.get_targets()[0].value
        arg_obf: ScopedValue = ScopedValue.create_naming_value("y_obf=" + v)
        arg_list.append(arg_obf)
        target_list = subnode.get_targets().copy()
        name = subnode.get_name()
        new_node = subnode.create_call_cell(cell=new_net, targets=target_list, args=arg_list, name=name)
        stree.replace(subnode, [new_node])

    def _traverse(stree, i=0):
        if len(path_list) == i:
            return
        for node in stree.nodes():
            if node.get_node_type() == NodeType.Tree and path_list[i] in node.get_name():
                sub_stree = TreeNodeHelper.get_sub_tree(node)
                _traverse(sub_stree, i+1)
                _insert_input(sub_stree, arg_name='y_obf')
                _insert_mul_by_name(sub_stree, after_name_list=target_list[i+1])
                _update_subnet(stree, sub_stree, node)

    main_stree = SymbolTree.create(model)
    _traverse(main_stree, 0)
    _insert_input(main_stree, arg_name='y_obf')
    _insert_mul_by_name(main_stree, after_name_list=target_list[0])
    new_net = main_stree.get_network()
    return new_net
