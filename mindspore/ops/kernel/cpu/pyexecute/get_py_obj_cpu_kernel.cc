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

namespace mindspore {
namespace kernel {
bool GetPyObjCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);
  return true;
}

bool GetPyObjCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                     const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "Launch get python object, inputs.size: " << inputs.size() << ", outputs: " << outputs.size();
  py::gil_scoped_acquire gil_acquire;

  //const std::string key = "tmp_key";
  const std::string key = inputs[0]->BuildValue()->cast<StringImmPtr>()->value();
  py::module mod = python_adapter::GetPyModule("mindspore.common._jit_fallback_utils");
  constexpr auto get_local_variable = "setattr_get_local_variable";
  auto ret = python_adapter::CallPyModFn(mod, get_local_variable, key);
  MS_LOG(ERROR) << "%%%%%%%% object to change: " << py::str(ret);

  AbstractBase *output = outputs[0];
  output->set_user_data<py::object>("python_object_result", std::make_shared<py::object>(ret));
  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, GetPyObj, GetPyObjCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
