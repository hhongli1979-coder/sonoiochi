/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <unordered_map>
#include "mindspore/ccsrc/pyboost/functions/customize/view_impl.h"
#include "mindspore/ops/view/real_view_strides_calc.h"
#include "mindspore/ccsrc/pyboost/auto_generate/view.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "mindspore/core/include/utils/stream_guard.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_reg.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"

namespace mindspore::kernel::pyboost {

using mindspore::tensor::TensorPtr;

inline TypeId GetRealTypeFromComplex(TypeId complex_type) {
  static const std::unordered_map<TypeId, TypeId> complex_to_real_map = {
    {kNumberTypeComplex, kNumberTypeFloat16},     // complex -> float16
    {kNumberTypeComplex64, kNumberTypeFloat32},   // complex64 -> float32
    {kNumberTypeComplex128, kNumberTypeFloat64},  // complex128 -> float64
  };

  auto it = complex_to_real_map.find(complex_type);
  if (it != complex_to_real_map.end()) {
    return it->second;
  }
  // if not found, return unknown
  return kTypeUnknown;
}

inline device::DeviceType GetDeviceTarget() { return OpRunStatus::Get().device_target(); }
template <typename GradFunc>
inline TensorPtr real_imag_view_impl(const TensorPtr &input_tensor, const GradFunc &grad_func, bool is_real_view) {
  auto input_data_type = input_tensor->data_type();
  TypeId data_type = GetRealTypeFromComplex(input_data_type);
  auto is_complex_data_type = data_type != kTypeUnknown;
  if (!is_real_view && !is_complex_data_type) {  // ImagView
    MS_EXCEPTION(TypeError) << "For primitive [ImagView], "
                            << "the input tensor data type must be complex64 or complex128, "
                            << "but got " << TypeIdToString(input_data_type) << ".";
  }
  data_type = is_complex_data_type ? data_type : input_data_type;
  auto storage_info = ops::RealImagViewBasicTypeCalc(input_tensor, is_real_view, is_complex_data_type);
  if (storage_info.empty()) {
    MS_EXCEPTION(ValueError) << "The storage info of RealView or ImagView input tensor is empty.";
  }
  const auto &device_target = GetDeviceTarget();
  OpRunStatus::Get().HeterBarrier(device_target);
  MS_LOG(DEBUG) << "RealImagView Call start";
  tensor::TensorPtrList outputs;
  // device info
  const auto &device_context = runtime::OpRunner::GetDeviceContext(device_target);
  auto cur_stream_id = CurrentStream::id();

  kernel::pyboost::PyBoostUtils::PrepareOpInputs(device_context, cur_stream_id, input_tensor);
  kernel::pyboost::PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info[0], &outputs, data_type);

  // Async
  kernel::pyboost::PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([input_tensor, device_context]() {
      MS_LOG(DEBUG) << "View device task RealImagView start";
      kernel::pyboost::PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
      MS_LOG(DEBUG) << "View device task RealImagView end";
    }));
  grad_func(outputs[0], input_tensor);
  MS_LOG(DEBUG) << "View RealImagView Call end";
  return outputs[0];
}
TensorPtr real_view_impl(const TensorPtr &input_tensor) {
  return real_imag_view_impl(input_tensor, AutoGradFactory::Get().ops_auto_grad_registers().RealViewGradFuncObj, true);
}

TensorPtr imag_view_impl(const TensorPtr &input_tensor) {
  return real_imag_view_impl(input_tensor, AutoGradFactory::Get().ops_auto_grad_registers().ImagViewGradFuncObj, false);
}

}  // namespace mindspore::kernel::pyboost
