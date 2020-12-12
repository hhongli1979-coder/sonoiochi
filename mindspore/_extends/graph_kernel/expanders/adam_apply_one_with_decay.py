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
# ===========================================================================
"""generate json desc for adam_apply_one_with_decay"""
from mindspore._extends.graph_kernel.model import model_builder as builder


def expand_adamapplyonewithdecay(expand_info):
    """AdamApplyOneWithDecay expander"""
    # get op info.
    input_desc_0 = expand_info['input_desc'][0]
    input_desc_1 = expand_info['input_desc'][1]
    input_desc_2 = expand_info['input_desc'][2]
    input_desc_3 = expand_info['input_desc'][3]
    input_desc_4 = expand_info['input_desc'][4]
    input_desc_5 = expand_info['input_desc'][5]
    input_desc_6 = expand_info['input_desc'][6]
    input_desc_7 = expand_info['input_desc'][7]
    input_desc_8 = expand_info['input_desc'][8]
    input_desc_9 = expand_info['input_desc'][9]
    input_desc_10 = expand_info['input_desc'][10]
    graph_builder = builder.GraphBuilder()

    # generate a graph.
    with graph_builder.graph_scope('main') as graph_scope:
        # create tensor input.
        input_0 = graph_builder.tensor(input_desc_0['shape'], input_desc_0['data_type'], input_desc_0['format'])
        input_1 = graph_builder.tensor(input_desc_1['shape'], input_desc_1['data_type'], input_desc_1['format'])
        input_2 = graph_builder.tensor(input_desc_2['shape'], input_desc_2['data_type'], input_desc_2['format'])
        input_3 = graph_builder.tensor(input_desc_3['shape'], input_desc_3['data_type'], input_desc_3['format'])
        input_4 = graph_builder.tensor(input_desc_4['shape'], input_desc_4['data_type'], input_desc_4['format'])
        const_mul_0 = graph_builder.tensor(input_desc_5['shape'], input_desc_5['data_type'], input_desc_5['format'])
        const_mul_1 = graph_builder.tensor(input_desc_6['shape'], input_desc_6['data_type'], input_desc_6['format'])
        const_mul_2 = graph_builder.tensor(input_desc_7['shape'], input_desc_7['data_type'], input_desc_7['format'])
        const_mul_3 = graph_builder.tensor(input_desc_8['shape'], input_desc_8['data_type'], input_desc_8['format'])
        const_mul_4 = graph_builder.tensor(input_desc_9['shape'], input_desc_9['data_type'], input_desc_9['format'])
        add2_y = graph_builder.tensor(input_desc_10['shape'], input_desc_10['data_type'], input_desc_10['format'])
        graph_scope.set_input(input_0, input_1, input_2, input_3, input_4, const_mul_0, const_mul_1, const_mul_2,
                              const_mul_3, const_mul_4, add2_y)

        # compute result
        square_0 = graph_builder.emit('Mul', [input_0, input_0])
        mul_3 = graph_builder.emit('Mul', [square_0, const_mul_3])
        mul_2 = graph_builder.emit('Mul', [input_1, const_mul_2])
        y_0 = graph_builder.emit('TensorAdd', [mul_3, mul_2])

        sqrt_0 = graph_builder.emit('Sqrt', [y_0])
        add_2 = graph_builder.emit('TensorAdd', [sqrt_0, add2_y])
        mul_0 = graph_builder.emit('Mul', [input_2, const_mul_0])
        mul_1 = graph_builder.emit('Mul', [input_0, const_mul_1])
        y_1 = graph_builder.emit('TensorAdd', [mul_0, mul_1])

        div_0 = graph_builder.emit('RealDiv', [y_1, add_2])
        mul_4 = graph_builder.emit('Mul', [input_3, const_mul_4])
        add_3 = graph_builder.emit('TensorAdd', [div_0, mul_4])
        mul_5 = graph_builder.emit('Mul', [add_3, input_4])
        y_2 = graph_builder.emit('Sub', [input_3, mul_5])

        # set graph output.
        graph_scope.set_output(y_0, y_1, y_2)

    graph = graph_builder.get()[0]
    return graph
