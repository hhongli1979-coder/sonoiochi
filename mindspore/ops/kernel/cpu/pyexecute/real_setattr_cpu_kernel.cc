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

#include "kernel/cpu/pyexecute/real_setattr_cpu_kernel.h"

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
namespace {
ValuePtr GetValueByAbstract(const abstract::AbstractBase *abstract) {
  MS_EXCEPTION_IF_NULL(abstract);
  if (!abstract->isa<kernel::KernelTensor>()) {
    MS_LOG(EXCEPTION) << "Invalid kernel tensor:" << abstract->ToString();
  }
  const auto &kernel_tensor = dynamic_cast<const kernel::KernelTensor *>(abstract);
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  if (kernel_tensor->user_data() != nullptr) {
    return std::make_shared<parse::PyObjectWrapper>(
      kernel_tensor->user_data()->get<kernel::PyExecuteOutputUserData>(kernel::PyExecuteOutputUserData::key)->obj,
      "graph python obj");
  }

  if (kernel_tensor->GetValueTrack() != nullptr && !kernel_tensor->GetValueTrack()->isa<ValueAny>()) {
    return kernel_tensor->GetValueTrack();
  } else if (IsShapeEmpty(kernel_tensor->GetShapeVector())) {
    auto type_id =
      (kernel_tensor->dtype_id() == TypeId::kTypeUnknown ? TypeId::kNumberTypeInt64 : kernel_tensor->dtype_id());
    return std::make_shared<tensor::Tensor>(type_id, kernel_tensor->GetShapeVector());
  }

  MS_LOG(DEBUG) << "Type:" << kernel_tensor->dtype_id() << " shape:" << kernel_tensor->GetShapeVector()
                << " size:" << kernel_tensor->size();
  auto real_value = kernel_tensor->GetValue();
  MS_EXCEPTION_IF_NULL(real_value);
  if (!real_value->isa<KernelTensorValue>()) {
    MS_LOG(EXCEPTION) << "Invalid kernel tensor value:" << real_value->ToString();
  }

  auto kernel_tensor_value = real_value->cast<KernelTensorValuePtr>();
  MS_EXCEPTION_IF_NULL(kernel_tensor_value);
  if (kernel_tensor->GetType() != nullptr && kernel_tensor->GetType()->isa<Number>()) {
    return common::AnfAlgo::ValueToScalar(kernel_tensor_value, kernel_tensor->GetType()->type_id());
  }

  tensor::TensorPtr tensor =
    std::make_shared<tensor::Tensor>(kernel_tensor->dtype_id(), kernel_tensor->GetShapeVector());
  MS_EXCEPTION_IF_NULL(tensor);
  if (LongToSize(tensor->data().nbytes()) != kernel_tensor_value->GetDataSize()) {
    MS_LOG(EXCEPTION) << "Invalid host tensor size:" << tensor->data().nbytes()
                      << " and kernel tensor size:" << kernel_tensor_value->GetDataSize() << " for pyexecute.";
  }
  auto data_ptr = tensor->data_c();
  MS_EXCEPTION_IF_NULL(data_ptr);
  const auto &res = memcpy_s(data_ptr, kernel_tensor_value->GetDataSize(), kernel_tensor_value->GetDataPtr(),
                             kernel_tensor_value->GetDataSize());
  if (res != EOK) {
    MS_LOG(EXCEPTION) << "memcpy failed. res: " << res << ", for tensor:" << tensor->ToString()
                      << " size:" << kernel_tensor_value->GetDataSize();
  }
  return tensor;
}
}  // namespace

bool RealSetattrCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);
  return true;
}

bool RealSetattrCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                     const std::vector<KernelTensor *> &outputs) {
  py::gil_scoped_acquire gil_acquire;
  constexpr size_t object_index = 0;
  constexpr size_t attr_name_index = 1;
  constexpr size_t target_start_index = 2;
  AbstractBase *object_input = inputs[object_index];
  AbstractBase *attr_name_input = inputs[attr_name_index];

  try {
    if (!object_input->has_user_data(attribute::kPythonObjectResult)) {
      MS_LOG(EXCEPTION) << "Fail to get python object from first input of RealSetattr.";
    }
    auto object = *(object_input->user_data<py::object>(attribute::kPythonObjectResult));
    const std::string &attr_name = attribute::GetAttributeNameFromAbstract(attr_name_input);

    size_t target_len = inputs.size() - target_start_index;
    py::object target_object;
    if (target_len == 1) {
      // Setattr target value is single element, such as Tensor, scalar.
      AbstractBase *target_input = inputs[target_start_index];
      auto target_value = GetValueByAbstract(target_input);
      MS_EXCEPTION_IF_NULL(target_value);
      target_object = ValueToPyData(target_value);
    } else {
      // List will be converted to tuple in backend. Use sequence_type to convert real sequence type back.
      if (!primitive_->HasAttr("sequence_type")) {
        MS_LOG(EXCEPTION) << "Failed to find sequence type for multiple target output.";
      }
      const auto &sequence_type = GetValue<std::string>(primitive_->GetAttr("sequence_type"));
      if (sequence_type == "tuple") {
        target_object = py::tuple(target_len);
      } else if (sequence_type == "list") {
        target_object = py::list(target_len);
      } else {
        MS_LOG(EXCEPTION) << "Invalid sequence type: " << sequence_type;
      }
      for (size_t i = target_start_index; i < inputs.size(); ++i) {
        AbstractBase *target_element_input = inputs[i];
        auto target_element_value = GetValueByAbstract(target_element_input);
        MS_EXCEPTION_IF_NULL(target_element_value);
        auto target_element_object = ValueToPyData(target_element_value);
        if (sequence_type == "tuple") {
          PyTuple_SET_ITEM(target_object.ptr(), i - target_start_index, target_element_object.inc_ref().ptr());
        } else {
          PyList_SET_ITEM(target_object.ptr(), i - target_start_index, target_element_object.inc_ref().ptr());
        }
      }
    }
    MS_LOG(INFO) << "target object: " << py::str(target_object);
    py::setattr(object, py::str(attr_name), target_object);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "RealSetattr launch failed:" << e.what();
    return false;
  }

  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, RealSetattr, RealSetattrCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
