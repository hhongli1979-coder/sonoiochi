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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PYFUNC_BASE_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PYFUNC_BASE_H_

#include <memory>
#include <string>
#include <vector>
#include <Python.h>
#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "backend/kernel_compiler/kernel.h"
#include "backend/kernel_compiler/gpu/pyfunc/py_func_utils.h"

namespace py = pybind11;
namespace mindspore {
namespace kernel {
// Class for executing pure Python function in C++ runtime.
// It is a base class for different device which design adopts Template Pattern.
//   The base class defines a framework including get Python function from anchor,
//      construct args, invoke Python function, processing results.
//   The subclasses define arguments format, results format, and copy methods.
// The Python function arguments and results could be either numpy array or scalar.
class PyFuncBase {
 public:
  PyFuncBase() : init_(false), func_id_(-1) {
    using std::placeholders::_1;
    using std::placeholders::_2;
    using std::placeholders::_3;
    copy_to_host_func_ = std::bind(&PyFuncBase::CopyToHost, this, std::placeholders::_1, _2, _3);
    copy_to_device_func_ = std::bind(&PyFuncBase::CopyToDevice, this, std::placeholders::_1, _2, _3);
  }
  virtual ~PyFuncBase() = default;

  // Build Python function input and output specific.
  void InitKernel(const CNodePtr &kernel_node);

  // Execute Python function.
  bool Execute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);

 protected:
  // The subclasses should override it according to target device.
  virtual void CopyToHost(void *dst, void *src, size_t size) = 0;
  virtual void CopyToDevice(void *dst, void *src, size_t size) = 0;

  bool init_;
  size_t func_id_;
  py::function py_func_;
  PyFuncArgumentInfo input_infos_;
  PyFuncArgumentInfo output_infos_;
  CopyToHostFunc copy_to_host_func_;
  CopyToHostFunc copy_to_device_func_;
  // The kernel hold the input tensors during execution to avoid dynamic malloc/free host memory.
  std::vector<std::shared_ptr<tensor::Tensor>> input_tensors_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PYFUNC_BASE_H_
