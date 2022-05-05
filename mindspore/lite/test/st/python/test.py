# Copyright 2022 Huawei Technologies Co., Ltd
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
Test lite python API.
"""
import mindspore_lite as mslite
import numpy as np

def test_cpu_benchmark():
    print_info("test_cpu_benchmark starts")
    print_info("step 1: set context")
    cpu_device_info = mslite.context.CPUDeviceInfo(enable_fp16=False)
    print("cpu_device_info: ", cpu_device_info)

    context = mslite.context.Context(thread_num=1, thread_affinity_mode=2)

    context.append_device_info(cpu_device_info)
    print("context: ", context)

    _run_benchmark_common(context)
    _run_benchmark_resize(context)
    print_info("test_ascend_benchmark ends")


def test_gpu_benchmark():
    print_info("test_gpu_benchmark starts")
    print_info("step 1: set context")
    gpu_device_info = mslite.context.GPUDeviceInfo(device_id=2, enable_fp16=False, precision_mode="")
    print("gpu_device_info: ", gpu_device_info)

    gpu_rank_id = gpu_device_info.get_rank_id()
    gpu_group_size = gpu_device_info.get_group_size()
    print("gpu_rank_id: ", gpu_rank_id)
    print("gpu_group_size: ", gpu_group_size)

    context = mslite.context.Context(thread_num=1, thread_affinity_mode=2)

    context.append_device_info(gpu_device_info)
    print("context: ", context)

    _run_benchmark_common(context)
    print_info("test_gpu_benchmark ends")


def test_ascend_benchmark():
    print_info("test_ascend_benchmark starts")
    print_info("step 1: set context")
    ascend_device_info = mslite.context.AscendDeviceInfo(device_id=2,
                                                         input_format="NHWC",
                                                         input_shape=None,
                                                         precision_mode="force_fp16",
                                                         op_select_impl_mode="high_performance",
                                                         dynamic_batch_size=None,
                                                         dynamic_image_size=None,
                                                         fusion_switch_config_path=None,
                                                         insert_op_cfg_path=None)
    print("ascend_device_info: ", ascend_device_info)
    cpu_device_info = mslite.context.CPUDeviceInfo(enable_fp16=False)
    print("cpu_device_info: ", cpu_device_info)

    context = mslite.context.Context(thread_num=1, thread_affinity_mode=2)

    context.append_device_info(ascend_device_info)
    context.append_device_info(cpu_device_info)
    print("context: ", context)

    _run_benchmark_common(context)
    print_info("test_ascend_benchmark ends")


def _run_benchmark_common(context):
    print_info("step 2: benchmark(common)")
    model = mslite.model.Model()
    model.build_from_file("mnist.tflite.ms", mslite.model.ModelType.MINDIR_LITE, context)
    # model.build_from_file("hdc_resnet_1w_class.onnx.ms", mslite.model.ModelType.MINDIR_LITE, context) #test for ascend
    print("model: ", model)

    inputs = model.get_inputs()
    if len(inputs) == 0:
        raise RuntimeError(f"Get input_data failed, inputs size = 0!")
    outputs = model.get_outputs()
    if len(outputs) == 0:
        raise RuntimeError(f"Get output_data failed, outputs size = 0!")
    print("input num: ", len(inputs))
    print("output num: ", len(outputs))

    in_data = np.fromfile("mnist.tflite.ms.bin", dtype=float)
    # in_data = np.fromfile("hdc_resnet_1w_class.onnx.ms.bin", dtype=float) #test for ascend
    inputs[0].set_data_from_numpy(in_data)
    print("input: ", inputs[0])

    model.predict(inputs, outputs)

    for output in outputs:
        print("output: ", output)
        data = output.get_data_to_numpy()
        print("data: ", data)


def _run_benchmark_resize(context):
    print_info("step 2: benchmark(resize)")
    model = mslite.model.Model()
    model.build_from_file("mnist.tflite.ms", mslite.model.ModelType.MINDIR_LITE, context)
    # model.build_from_file("hdc_resnet_1w_class.onnx.ms", mslite.model.ModelType.MINDIR_LITE, context) #test for ascend
    print("model: ", model)

    inputs = model.get_inputs()
    if len(inputs) == 0:
        raise RuntimeError(f"Get input_data failed, inputs size = 0!")
    outputs = model.get_outputs()
    if len(outputs) == 0:
        raise RuntimeError(f"Get output_data failed, outputs size = 0!")
    print("input num: ", len(inputs))
    print("output num: ", len(outputs))

    in_data = np.fromfile("mnist.tflite.ms.bin", dtype=float)
    # in_data = np.fromfile("hdc_resnet_1w_class.onnx.ms.bin", dtype=float) #test for ascend
    inputs[0].set_data_from_numpy(in_data)
    print("input before resize: ", inputs[0])
    print("input before resize: ", inputs[0].get_data())

    inputsdata = []
    for tensor in inputs:
        inputsdata.append(tensor._tensor)
    shape = [[1, 28, 28, 1]]
    ret = model.resize(inputsdata, shape)
    for index in range(len(inputs)):
        inputs[index]._tensor = inputsdata[index]
    print("input after resize: ", inputs[0])
    print("input after resize: ", inputs[0].get_data())

    model.predict(inputs, outputs)

    for output in outputs:
        print("output: ", output)
        data = output.get_data_to_numpy()
        print("data: ", data)


def _run_creat_model_complicated(context):
    print_info("step 2: benchmark(common)")
    model = mslite.model.Model()
    model.build_from_buff(, context)
    # model.build_from_file("hdc_resnet_1w_class.onnx.ms", mslite.model.ModelType.MINDIR_LITE, context) #test for ascend
    print("model: ", model)

    inputs = model.get_inputs()
    if len(inputs) == 0:
        raise RuntimeError(f"Get input_data failed, inputs size = 0!")
    outputs = model.get_outputs()
    if len(outputs) == 0:
        raise RuntimeError(f"Get output_data failed, outputs size = 0!")
    print("input num: ", len(inputs))
    print("output num: ", len(outputs))

    in_data = np.fromfile("mnist.tflite.ms.bin", dtype=float)
    # in_data = np.fromfile("hdc_resnet_1w_class.onnx.ms.bin", dtype=float) #test for ascend
    inputs[0].set_data_from_numpy(in_data)
    print("input: ", inputs[0])

    model.predict(inputs, outputs)

    for output in outputs:
        print("output: ", output)
        data = output.get_data_to_numpy()
        print("data: ", data)


def print_info(str):
    print("----------------------", str, "----------------------")


if __name__ == "__main__":
    test_cpu_benchmark()
    test_gpu_benchmark()
    test_ascend_benchmark()
