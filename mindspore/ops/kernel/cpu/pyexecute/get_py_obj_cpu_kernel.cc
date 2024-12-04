/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/pyexecute/get_py_obj_cpu_kernel.h"

#include <algorithm>
#include <memory>
#include <vector>
#include <utility>

#include "Eigen/Core"
#include "abstract/utils.h"
#include "ir/anf.h"
#include "plugin/device/cpu/hal/device/cpu_common.h"
#include "include/common/fallback.h"
#include "include/common/utils/python_adapter.h"
#include "include/common/utils/python_fallback_running.h"
#include "include/backend/py_execute_utils.h"
#include "include/backend/optimizer/helper.h"
#include "plugin/factory/ms_factory.h"
#include "mindspore/ccsrc/pipeline/jit/ps/parse/resolve.h"
#include "utils/trace_base.h"
#include "include/common/attribute.h"

namespace mindspore {
namespace kernel {
bool GetPyObjCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);
  MS_EXCEPTION_IF_CHECK_FAIL(inputs.size() == kGetPyObjInputSize,
                             "GetPyObj should have one input but got " + std::to_string(inputs.size()) + " inputs");
  MS_EXCEPTION_IF_CHECK_FAIL(outputs.size() == kGetPyObjOutputSize,
                             "GetPyObj should have one output but got " + std::to_string(outputs.size()) + " outputs");
  return true;
}

bool GetPyObjCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                     const std::vector<KernelTensor *> &outputs) {
  py::gil_scoped_acquire gil_acquire;
  constexpr size_t key_index = 0;
  auto key_input = inputs[key_index];
  MS_EXCEPTION_IF_NULL(key_input);
  const auto &key = attribute::GetAttributeNameFromAbstract(key_input);
  auto ret = attribute::GetObjectByKey(key);
  AbstractBase *output = outputs[0];
  output->set_user_data<py::object>(attribute::kPythonObjectResult, std::make_shared<py::object>(ret));
  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, GetPyObj, GetPyObjCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
