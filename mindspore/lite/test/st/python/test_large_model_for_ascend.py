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
"""
Test lite Infeence for large model in ascend.
"""
import sys
import os
import traceback
import numpy as np
import mindspore_lite as mslite


def prepare_inputs_data(inputs, file_path, input_shapes):
    if file_path[0] == "random":
        print("use random data as input data.")
        for i in range(len(inputs)):
            dtype = inputs[i].dtype
            if dtype == mslite.DataType.FLOAT32:
                random_data = np.random.random(input_shapes[i]).astype(np.float32)
            elif dtype == mslite.DataType.INT32:
                random_data = np.random.random(input_shapes[i]).astype(np.int32)
            elif dtype == mslite.DataType.INT64:
                random_data = np.random.random(input_shapes[i]).astype(np.int64)
            else:
                raise RuntimeError('not support DataType!')
            inputs[i].shape = input_shapes[i]
            inputs[i].set_data_from_numpy(random_data)
        return
    for i in range(len(inputs)):
        dtype = inputs[i].dtype
        if dtype == mslite.DataType.FLOAT32:
            in_data = np.fromfile(file_path[i], dtype=np.float32)
        elif dtype == mslite.DataType.INT32:
            in_data = np.fromfile(file_path[i], dtype=np.int32)
        elif dtype == mslite.DataType.INT64:
            in_data = np.fromfile(file_path[i], dtype=np.int64)
        else:
            raise RuntimeError('not support DataType!')
        inputs[i].shape = input_shapes[i]
        inputs[i].set_data_from_numpy(in_data)


def model_common_predict(context, model_path, in_data_path, input_shapes):
    model = mslite.Model()
    model.build_from_file(model_path, mslite.ModelType.MINDIR, context)
    inputs = model.get_inputs()
    for input_tensor in inputs:
        input_shape = input_tensor.shape
        if -1 in input_shape:
            model.resize(inputs, input_shapes)
            break
    prepare_inputs_data(inputs, in_data_path, input_shapes)
    outputs = model.predict(inputs)
    # comparison_accuracy(outputs)


def create_backend_acl_context():
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = 0
    context.cpu.thread_num = 2
    context.cpu.thread_affinity_mode = 0


def comparison_accuracy(outputs, benchmark_data):
    return None


def get_input_data(model, input_shapes, in_data_file_list):
    input_tensors = model.get_inputs()
    if in_data_file_list is None:
        for i in range(len(input_tensors)):
            dtype = input_tensors[i].dtype
            if dtype == mslite.DataType.FLOAT32:
                random_data = np.random.random(input_shapes[i]).astype(np.float32)
            elif dtype == mslite.DataType.INT32:
                random_data = np.random.random(input_shapes[i]).astype(np.int32)
            elif dtype == mslite.DataType.INT64:
                random_data = np.random.random(input_shapes[i]).astype(np.int64)
            else:
                raise RuntimeError('not support DataType!')
            input_tensors[i].shape = input_shapes[i]
            input_tensors[i].set_data_from_numpy(random_data)
    else:
        for i in range(len(input_tensors)):

            dtype = input_tensors[i].dtype
            if dtype == mslite.DataType.FLOAT32:
                in_data = np.fromfile(in_data_file_list[i], dtype=np.float32)
            elif dtype == mslite.DataType.INT32:
                in_data = np.fromfile(in_data_file_list[i], dtype=np.int32)
            elif dtype == mslite.DataType.INT64:
                in_data = np.fromfile(in_data_file_list[i], dtype=np.int64)
            else:
                raise RuntimeError('not support DataType!')
            input_tensors[i].shape = input_shapes[i]
            input_tensors[i].set_data_from_numpy(in_data)


# def get_benchmark_data(benchmark_data_file_list):
#     benchamrk_data = []
#     for data_file in benchmark_data_file_list:
#     return None


def model_predict(model, input_shapes, in_data_file_list, benchmark_data_file_list=None):
    inputs_tensor = get_input_data(model, input_shapes, in_data_file_list)
    benchmark_data = get_benchmark_data(benchmark_data_file_list)
    outputs = model.predict(inputs_tensor)  # input is numpy or mslite.Tensor
    # if benchmark_data_file_list is not None:
    #     outputs_data = [tensor.get_data_to_numpy() for tensor in outputs]
    #     comparison_accuracy(outputs_data, benchmark_data)
    print("model predict success.")


def build_mslite_model(backend, model_path, config_file):
    if backend = "ACL":
        context = create_backend_acl_context()
        model = mslite.Model()
        model.build_from_file(model_path, mslite.ModelType.MINDIR, context)
    else:
        raise RuntimeError('not support GE!')
    return model

    # ============================ test_inference_for_acl ============================


def test_inference_for_acl(model_path, input_shapes, in_data_file_list, benchmark_data_file_list, config_path):
    model = build_mslite_model(backend, model_path, config_path)
    model_predict(model, input_shapes, in_data_file_list, benchmark_data_file_list)


if __name__ == '__main__':
    model_file = sys.argv[1]
    input_shapes_str = sys.argv[2]
    backend = sys.argv[3]  # "GE" or "ACL"
    in_data_file = sys.argv[4]
    benchamrk_data_file = sys.argv[5]
    config_path = sys.argv[6]

    shapes = []
    input_shapes_list = input_shapes_str.split(":")
    for input_dims in input_shapes_list:
        dim = []
        dims = input_dims.split(",")
        for d in dims:
            dim.append(int(d))
        shapes.append(dim)
    in_data_file_list = in_data_file.split(",")
    benchmark_data_file_list = benchamrk_data_file.split(",")

    if backend == "ACL":
        test_inference_for_acl(model_file, shapes, in_data_file_list, benchmark_data_file_list, config_path)
        print("run model inference cpu success.")
    elif backend == "GE":
        raise RuntimeError('not support GE!')
    else:
        raise RuntimeError('not support backend!')
    print("run success.")
