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

#include "kernel/cpu/pyexecute/get_attr_grad_cpu_kernel.h"

#include <algorithm>
#include <memory>
#include <vector>
#include <utility>

#include "Eigen/Core"
#include "abstract/utils.h"
#include "ir/anf.h"
#include "plugin/device/cpu/hal/device/cpu_common.h"
#include "include/common/utils/convert_utils_py.h"
#include "include/common/utils/python_fallback_running.h"
#include "include/backend/py_execute_utils.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/py_execute_utils.h"
#include "plugin/factory/ms_factory.h"
#include "mindspore/ccsrc/pipeline/jit/ps/parse/resolve.h"
#include "utils/trace_base.h"
#include "include/common/attribute.h"
#include "include/backend/py_execute_utils.h"
#include "kernel/cpu/pyexecute/py_execute_cpu_kernel.h"

namespace mindspore {
namespace kernel {
bool GetAttrGradCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);
  return true;
}

bool GetAttrGradCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                       const std::vector<KernelTensor *> &outputs) {
  py::gil_scoped_acquire gil_acquire;
  constexpr auto object_index = 0;
  constexpr auto attr_name_index = 1;
  AbstractBase *object_input = inputs[object_index];
  AbstractBase *attr_name_input = inputs[attr_name_index];
  try {
    if (!object_input->has_user_data(attribute::kPythonObjectResult)) {
      MS_LOG(EXCEPTION) << "Fail to get python object from first input of GetAttrGrad.";
    }
    auto object = *(object_input->user_data<py::object>(attribute::kPythonObjectResult));
    const std::string &attr_name = attribute::GetAttributeNameFromAbstract(attr_name_input);
    const auto &attr_grad_key = attribute::GenerateAttrGradKey(object, attr_name);
    if (!attribute::CheckKeyInObjectMap(attr_grad_key)) {
      MS_LOG(EXCEPTION) << "Fail to get attribute result for key: " << attr_grad_key;
    }
    auto result = attribute::GetObjectByKey(attr_grad_key);
    if (result.ptr() == nullptr) {
      MS_LOG(EXCEPTION) << "Fail to get object with key " << attr_grad_key;
    }

    if (outputs.size() == 1) {
      auto tensor = pyexecute::GetValueByPyObj(result);
      if (outputs[0]->size() != LongToSize(tensor->data().nbytes())) {
        MS_LOG(EXCEPTION) << "Invalid output size:" << outputs[0]->size()
                          << " and tensor size:" << tensor->data().nbytes();
      }
      const auto &res = memcpy_s(reinterpret_cast<char *>(outputs[0]->device_ptr()), outputs[0]->size(),
                                 tensor->data_c(), outputs[0]->size());
      if (res != EOK) {
        MS_LOG(EXCEPTION) << "memcpy failed. res: " << res << ", for tensor:" << tensor->ToString()
                          << " size:" << outputs[0]->size();
      }
    } else {
      auto attr_tuple = py::cast<py::tuple>(result);
      if (py::len(attr_tuple) != outputs.size()) {
        MS_LOG(EXCEPTION) << "For GetAttrGrad, size not match. Length of attribute is " << py::len(attr_tuple)
                          << " and length of outputs is " << outputs.size();
      }
      for (size_t i = 0; i < outputs.size(); ++i) {
        auto cur_tensor = pyexecute::GetValueByPyObj(attr_tuple[i]);
        if (outputs[i]->size() != LongToSize(cur_tensor->data().nbytes())) {
          MS_LOG(EXCEPTION) << "Invalid output size:" << outputs[i]->size()
                            << " and tensor size:" << cur_tensor->data().nbytes();
        }
        const auto &res = memcpy_s(reinterpret_cast<char *>(outputs[i]->device_ptr()), outputs[i]->size(),
                                   cur_tensor->data_c(), outputs[i]->size());
        if (res != EOK) {
          MS_LOG(EXCEPTION) << "memcpy failed. res: " << res << ", for tensor:" << cur_tensor->ToString()
                            << " size:" << outputs[i]->size();
        }
      }
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "GetAttrGrad launch failed:" << e.what();
    return false;
  }

  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, GetAttrGrad, GetAttrGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

