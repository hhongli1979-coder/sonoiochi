/**
 * Copyright 2019 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "backend/kernel_compiler/gpu/pyfunc/py_func_kernel.h"

#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <Python.h>
#include "runtime/device/gpu/gpu_buffer_mgr.h"
#include "runtime/device/gpu/gpu_common.h"
#include "runtime/device/gpu/gpu_device_address.h"
#include "pybind_api/ir/tensor_py.h"
#include "backend/kernel_compiler/gpu/data/dataset_utils.h"

namespace mindspore {
namespace kernel {
bool PyFuncKernel::Init(const CNodePtr &kernel_node) {
  func_id_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "fn_id");
  in_shapes_ = AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel_node, "in_shapes");
  in_types_ = AnfAlgo::GetNodeAttr<std::vector<TypePtr>>(kernel_node, "in_types");
  out_shapes_ = AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel_node, "out_shapes");
  out_types_ = AnfAlgo::GetNodeAttr<std::vector<TypePtr>>(kernel_node, "out_types");
  InitSizeLists();

  for (size_t i = 0; i < in_shapes_.size(); i++) {
    auto tensor = std::make_shared<tensor::Tensor>(in_types_[i]->type_id(), in_shapes_[i]);
    cudaHostRegister(tensor->data_c(), tensor->Size(), cudaHostRegisterDefault);
    input_tensors_.push_back(tensor);
  }

  // The `GpuKernel::Init` is running in the thread already holding the gil, so we should not acquire the gil again
  // here. The implement may change depends on `Executor::CompileGraph`.
  if (Py_IsInitialized() != true) {
    MS_LOG(ERROR) << "Py_IsInitialized failed";
    return false;
  }

  return true;
}

bool PyFuncKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                          const std::vector<AddressPtr> &outputs, void *stream) {
  if (Py_IsInitialized() != true) {
    MS_LOG(ERROR) << "Py_IsInitialized failed.";
    return false;
  }

  py::gil_scoped_acquire gil_acquire;
  // Parse Python function in `GpuKernel::Launch` instead of `GpuKernel::Init`.
  // The `GpuKernel::Init` running in different context depends on the execution mode:
  //   Graph Mode + nn.Cell: hold the GIL as `Executor::CompileGraph` marking `long_run` true.
  //   PyNative Mode: Invoke by `Executor::RunOp` which release GIL.
  //   Graph Mode + Primitive: Invoke by `Executor::RunOp` but MsContext shows Graph_Mode.
  if (!init_) {
    ParsePyFunc();
    init_ = true;
  }

  py::object result;
  if (inputs.size()) {
    py::tuple args = RawMemToArray(inputs, reinterpret_cast<cudaStream_t>(stream));
    result = py_func_(*args);
  } else {
    result = py_func_();
  }

  if (outputs.empty()) {
    return true;
  }

  if (py::isinstance<py::tuple>(result)) {
    py::tuple result_tuple = result.cast<py::tuple>();
    if (result_tuple.size() != outputs.size()) {
      MS_LOG(ERROR) << "The output num is: " << result_tuple.size() << ", with " << outputs.size() << " expect.";
      return false;
    }
    for (size_t i = 0; i < result_tuple.size(); ++i) {
      const auto &array = result_tuple[i].cast<py::array>();
      ArrayToRawMem(array, outputs[i], reinterpret_cast<cudaStream_t>(stream));
    }
  } else if (py::isinstance<py::array>(result)) {
    if (outputs.size() != 1) {
      MS_LOG(ERROR) << "The output num is 1, with " << outputs.size() << " expect.";
      return false;
    }
    ArrayToRawMem(result.cast<py::array>(), outputs[0], reinterpret_cast<cudaStream_t>(stream));
  } else if (!result.is_none()) {
    MS_LOG(ERROR) << "The Python function outputs should be one of `numpy array tuple`, `numpy array` or `none`.";
    return false;
  }

  return true;
}

void PyFuncKernel::ParsePyFunc() {
  const string module_name = "mindspore.ops.operations.other_ops";
  const string func_name = "get_pyfunc";
  py::module module = py::module::import(module_name.c_str());
  py::object get_pyfunc_obj = module.attr(func_name.c_str());
  if (get_pyfunc_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find a python function named " << func_name << "in module" << module_name;
  }

  py::function get_pyfunc = get_pyfunc_obj.cast<py::function>();
  py::object py_func_obj = get_pyfunc(py::int_(func_id_));
  if (py_func_obj.is_none()) {
    MS_LOG(EXCEPTION) << "Cannot find python func with id: " << func_id_;
  }
  py_func_ = py_func_obj.cast<py::function>();
}

py::tuple PyFuncKernel::RawMemToArray(const std::vector<AddressPtr> &inputs, cudaStream_t stream) {
  py::tuple args(inputs.size());
  for (size_t i = 0; i < inputs.size(); i++) {
    const tensor::TensorPtr &tensor = input_tensors_[i];
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(tensor->data_c(), inputs[i]->addr, inputs[i]->size, cudaMemcpyDeviceToHost, stream),
      "cudaMemcpyAsync failed.");
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(stream), "cudaStreamSynchronize failed");
    args[i] = tensor::TensorPy::AsNumpy(*tensor);
  }
  return args;
}

void PyFuncKernel::ArrayToRawMem(const py::array &array, const AddressPtr &address, cudaStream_t stream) {
  if (static_cast<unsigned int>(array.flags()) & pybind11::detail::npy_api::NPY_ARRAY_C_CONTIGUOUS_) {
    const py::buffer_info &buf_info = array.request();
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(address->addr, buf_info.ptr, address->size, cudaMemcpyHostToDevice, stream),
      "cudaMemcpyAsync failed.");
  } else {
    // Transform numpy array to row major buffer.
    Py_buffer pybuf;
    if (PyObject_GetBuffer(array.ptr(), &pybuf, PyBUF_ANY_CONTIGUOUS)) {
      MS_LOG(EXCEPTION) << "Failed to get buffer from the input!";
    }

    auto buffer = std::make_unique<char[]>(pybuf.len);
    if (PyBuffer_ToContiguous(buffer.get(), &pybuf, pybuf.len, 'C')) {
      MS_LOG(EXCEPTION) << "Can't copy numpy.ndarray to a contiguous buffer.";
    }
    PyBuffer_Release(&pybuf);

    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(address->addr, buffer.get(), address->size, cudaMemcpyHostToDevice, stream),
      "cudaMemcpyAsync failed.");
  }
}

size_t PyFuncKernel::SizeInByte(const std::vector<int64_t> &shape, const TypePtr &type) {
  size_t size = UnitSizeInBytes(type->type_id());
  for (size_t i = 0; i < shape.size(); i++) {
    size *= shape[i];
  }
  return size;
}

void PyFuncKernel::InitSizeLists() {
  for (size_t i = 0; i < in_shapes_.size(); i++) {
    input_size_list_.push_back(SizeInByte(in_shapes_[i], in_types_[i]));
  }

  for (size_t j = 0; j < out_shapes_.size(); j++) {
    output_size_list_.push_back(SizeInByte(out_shapes_[j], out_types_[j]));
  }

  // Add an extra placeholder when output is none.
  if (output_size_list_.empty()) {
    output_size_list_.push_back(sizeof(int32_t));
  }
}

const std::vector<size_t> &PyFuncKernel::GetInputSizeList() const { return input_size_list_; }
const std::vector<size_t> &PyFuncKernel::GetOutputSizeList() const { return output_size_list_; }
const std::vector<size_t> &PyFuncKernel::GetWorkspaceSizeList() const { return workspace_size_list_; }
}  // namespace kernel
}  // namespace mindspore
