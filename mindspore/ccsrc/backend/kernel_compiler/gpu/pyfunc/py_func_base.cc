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
#include "backend/kernel_compiler/gpu/pyfunc/py_func_base.h"

#include <memory>
#include <string>
#include <vector>
#include <Python.h>
#include "runtime/device/gpu/gpu_device_address.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "pybind_api/ir/tensor_py.h"

namespace mindspore {
namespace kernel {

void PyFuncBase::InitKernel(const CNodePtr &kernel_node) {
  const auto &in_shapes = AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel_node, "in_shapes");
  const auto &in_types = AnfAlgo::GetNodeAttr<std::vector<TypePtr>>(kernel_node, "in_types");
  const auto &out_shapes = AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel_node, "out_shapes");
  const auto &out_types = AnfAlgo::GetNodeAttr<std::vector<TypePtr>>(kernel_node, "out_types");

  for (size_t i = 0; i < in_shapes.size(); i++) {
    auto tensor = std::make_shared<tensor::Tensor>(in_types[i]->type_id(), in_shapes[i]);
    input_tensors_.push_back(tensor);

    const auto &object_type = in_shapes[i].empty() ? PythonOjectType::kScalar : PythonOjectType::kNumpyArray;
    input_infos_.object_types.emplace_back(object_type);
  }
  input_infos_.dtypes = in_types;
  input_infos_.shapes = in_shapes;


  for (size_t j = 0; j < out_shapes.size(); j++) {
    const auto &object_type = out_shapes[j].empty() ? PythonOjectType::kScalar : PythonOjectType::kNumpyArray;
    output_infos_.object_types.emplace_back(object_type);
  }
  output_infos_.dtypes = out_types;
  output_infos_.shapes = out_shapes;
}


bool PyFuncBase::Execute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  if (Py_IsInitialized() != true) {
    MS_LOG(ERROR) << "Py_IsInitialized failed.";
    return false;
  }

  py::object result;
  if (inputs.size()) {
    py::tuple args = PyFuncUtils::RawMemoryToPyObjects(inputs, input_infos_, input_tensors_, copy_to_host_func_);
    result = py_func_(*args);
  } else {
    result = py_func_();
  }

  if (output_infos_.shapes.empty()) {
    return true;
  }

  PyFuncUtils::PyObjectToRawMemorys(result, output_infos_, outputs, copy_to_device_func_);
  return true;
}
}  // namespace kernel
}  // namespace mindspore
