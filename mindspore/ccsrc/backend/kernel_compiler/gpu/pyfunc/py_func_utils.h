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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_UTILS_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_UTILS_H_

#include <memory>
#include <string>
#include <vector>
#include <Python.h>
#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "backend/kernel_compiler/kernel.h"

namespace mindspore {
namespace kernel {
namespace py = pybind11;
using CopyToHostFunc = std::function<void(void *dst, void *src, size_t size)>;
using CopyToDeviceFunc = std::function<void(void *dst, void *src, size_t size)>;

enum class PythonOjectType : char { kScalar, kNumpyArray };

struct PyFuncArgumentInfo {
  std::vector<std::vector<int64_t>> shapes;
  std::vector<TypePtr> dtypes;
  std::vector<PythonOjectType> object_types;
};

class PyFuncUtils {
 public:
  // Get Python function object by id from anchor.
  // The Python function should be registered to Python first as the Primitive attributes do not support Python object.
  static py::function GetPythonFunc(const int64_t &func_id);

  // Convert raw memory to Python object including scalar or numpy array.
  static py::tuple RawMemoryToPyObjects(const std::vector<AddressPtr> &inputs, const PyFuncArgumentInfo &inputs_spec,
                                        const std::vector<tensor::TensorPtr> &tensors, const CopyToHostFunc &copy_func);

  // Convert Python object including scalar or numpy array to raw memory.
  static void PyObjectToRawMemorys(const py::object &object, const PyFuncArgumentInfo &outputs_spec,
                                   const std::vector<AddressPtr> &outputs, const CopyToDeviceFunc &copy_func);

  // Caculate the bytes with shape and type.
  static size_t SizeInByte(const std::vector<int64_t> &shape, const TypePtr &type);
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_UTILS_H_
