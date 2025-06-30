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
#include "include/common/utils/tensor_utils.h"
#include "pynative/pynative_utils.h"
#include "pyboost/functions/auto_grad_guard.h"
#include "pyboost/functions/auto_generate/functions.h"
namespace mindspore {
namespace view {
py::object Pyboost_Reshape_Impl(const PrimitivePtr &prim, const std::vector<ops::OP_DTYPE> &source_type,
                                const ValuePtr &input, const std::vector<int64_t> &shape) {
  MS_LOG(DEBUG) << "Run Pyboost_Reshape start";
  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(py_output);

  uint32_t stream_id = 0;
  bool requires_grad = pynative::GradState::Get().RequiresGrad();
  const auto &pynative_executor = pynative::PyNativeAlgo::Common::GetPyNativeExecutor();
  pynative::AsyncStatus async_status = {
    .disable_mix_precision = true,
    .is_jit_compiling = pynative_executor->forward_executor()->is_jit_compiling(),
    .custom_bprop_cell_count = pynative_executor->grad_executor()->custom_bprop_cell_count()};

  DispatchOp(std::make_shared<pynative::PyboostPromiseTask>(
    [input, shape, prim, promises, stream_id, requires_grad,
     async_status](const pynative::PyboostOpRunInfoPtr &op_run_info) {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(stream_id);

      // stub tensor to tensor.
      auto input_tensor = pynative::PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, requires_grad);

      kernel::pyboost::OpRunStatus::Get().set_run_info(kernel::pyboost::OpStatus(
        async_status.disable_mix_precision,
        async_status.is_jit_compiling,
        async_status.custom_bprop_cell_count,
        MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET)));

      kernel::pyboost::RequireGradGuard require_grad_guard(requires_grad);

      auto outputs = kernel::pyboost::reshape(input_tensor, shape);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);
      (void)kernel::pyboost::OpRunStatus::Get().GetLastOp();
      tensor::SetPromise(promises, outputs);
    },
    [promises]() { tensor::SetException(promises); }, nullptr));

  MS_LOG(DEBUG) << "Run Pyboost_Reshape end";
  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output));
}

py::object Pyboost_ExpandDims_Impl(const PrimitivePtr &prim, const std::vector<ops::OP_DTYPE> &source_type,
                                   const ValuePtr &input_x, const int64_t &axis) {
  MS_LOG(DEBUG) << "Run Pyboost_ExpandDims start";
  auto op_run_info = pynative::PyNativeAlgo::PyBoost::Init_Pyboost(prim);
  op_run_info->source_type = source_type;
  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(py_output);

  DispatchOp(std::make_shared<pynative::PyboostPromiseTask>(
    [input_x, axis, prim, promises](const pynative::PyboostOpRunInfoPtr &op_run_info) {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->stream_id);

      // stub tensor to tensor.
      auto input_x_tensor =
        pynative::PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, false, op_run_info->requires_grad);

      kernel::pyboost::OpRunStatus::Get().set_run_info(kernel::pyboost::OpStatus(
        op_run_info->async_status.disable_mix_precision, op_run_info->async_status.is_jit_compiling,
        op_run_info->async_status.custom_bprop_cell_count, op_run_info->device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

      auto outputs = kernel::pyboost::expand_dims(input_x_tensor, axis);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);
      (void)kernel::pyboost::OpRunStatus::Get().GetLastOp();
      tensor::SetPromise(promises, outputs);
    },
    [promises]() { tensor::SetException(promises); }, op_run_info));

  MS_LOG(DEBUG) << "Run Pyboost_ExpandDims end";
  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output));
}
}  // namespace view
}  // namespace mindspore
