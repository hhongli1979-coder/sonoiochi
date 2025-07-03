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

#include "pynative/op_function/customize/pyboost_view_impl.h"

#include <vector>
#include <memory>
#include <string>

#include "mindspore/ccsrc/include/common/utils/tensor_py.h"
#include "mindspore/ccsrc/include/common/utils/tensor_utils.h"
#include "mindspore/ccsrc/pynative/forward/forward_task.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pynative/pynative_utils.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"

namespace mindspore {
namespace view {
py::object Pyboost_Reshape_Impl(const ValuePtr &input, const std::vector<int64_t> &shape) {
  MS_LOG(DEBUG) << "Run Pyboost_Reshape start";

  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(py_output);

  // AsyncStatus
  const auto &pynative_executor = pynative::PyNativeAlgo::Common::GetPyNativeExecutor();
  bool is_jit_compiling = pynative_executor->forward_executor()->is_jit_compiling();
  size_t custom_bprop_cell_count = pynative_executor->grad_executor()->custom_bprop_cell_count();

  // Device Info
  const auto &device_target = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  const auto &device_context = runtime::OpRunner::GetDeviceContext(device_target);
  auto cur_stream_id = device_context->device_res_manager_->GetCurrentStreamId();

  bool requires_grad = pynative::GradState::Get().RequiresGrad();

  DispatchOp(std::make_shared<pynative::ViewPyboostPromiseTask>(
    [input, shape, promises, is_jit_compiling, custom_bprop_cell_count, requires_grad, device_target, cur_stream_id]() {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(cur_stream_id);

      // stub tensor to tensor.
      auto input_tensor = pynative::PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, requires_grad);

      kernel::pyboost::OpRunStatus::Get().set_run_info(
        kernel::pyboost::OpStatus(true, is_jit_compiling, custom_bprop_cell_count, device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(requires_grad);

      auto outputs = kernel::pyboost::reshape(input_tensor, shape);

      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      tensor::SetPromise(promises, outputs);
    },
    [promises]() { tensor::SetException(promises); }));

  MS_LOG(DEBUG) << "Run Pyboost_Reshape end";

  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output));
}

py::object Pyboost_ExpandDims_Impl(const ValuePtr &input_x, const int64_t &axis) {
  MS_LOG(DEBUG) << "Run Pyboost_ExpandDims start";

  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(py_output);

  // AsyncStatus
  const auto &pynative_executor = pynative::PyNativeAlgo::Common::GetPyNativeExecutor();
  bool is_jit_compiling = pynative_executor->forward_executor()->is_jit_compiling();
  size_t custom_bprop_cell_count = pynative_executor->grad_executor()->custom_bprop_cell_count();

  // Device Info
  const auto &device_target = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  const auto &device_context = runtime::OpRunner::GetDeviceContext(device_target);
  auto cur_stream_id = device_context->device_res_manager_->GetCurrentStreamId();

  bool requires_grad = pynative::GradState::Get().RequiresGrad();

  DispatchOp(std::make_shared<pynative::ViewPyboostPromiseTask>(
    [input_x, axis, promises, is_jit_compiling, custom_bprop_cell_count, requires_grad, device_target,
     cur_stream_id]() {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(cur_stream_id);

      // stub tensor to tensor.
      auto input_tensor = pynative::PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, false, requires_grad);

      kernel::pyboost::OpRunStatus::Get().set_run_info(
        kernel::pyboost::OpStatus(true, is_jit_compiling, custom_bprop_cell_count, device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(requires_grad);

      auto outputs = kernel::pyboost::expand_dims(input_tensor, axis);

      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      tensor::SetPromise(promises, outputs);
    },
    [promises]() { tensor::SetException(promises); }));

  MS_LOG(DEBUG) << "Run Pyboost_ExpandDims end";

  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output));
}
}  // namespace view
}  // namespace mindspore
