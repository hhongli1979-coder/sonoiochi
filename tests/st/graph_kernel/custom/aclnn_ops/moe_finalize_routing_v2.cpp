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

#include "ms_extension.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"
#include "mindspore/ccsrc/debug/profiler/profiler.h"
#include "runtime/pynative/op_runner.h"
#include "runtime/pynative/op_executor.h"
#include "mindspore/ccsrc/include/common/runtime_conf/runtime_conf.h"
#include "mindspore/ccsrc/runtime/pynative/task/device_task.h"
#include "mindspore/ccsrc/plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ops/kernel/ascend/pyboost/aclnn_utils.h"

using BaseTensorPtr = mindspore::tensor::BaseTensorPtr;
using BaseTensorPtrList = mindspore::tensor::BaseTensorPtrList;

namespace mindspore::kernel::pyboost {
void CustomPyboostExecutor(const std::string &opname, const BaseTensorPtrList &inputs, const BaseTensorPtrList &outputs,
                           const std::function<void()> &exec_func) {
  mindspore::runtime::ProfilerRecorder profiler(mindspore::runtime::ProfilerModule::kPynative,
                                                mindspore::runtime::ProfilerEvent::kRunOp, opname);
  auto stream_id = PyBoostUtils::cur_stream_id();
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  PyBoostUtils::PrepareOpInputs(device_context, stream_id, inputs);
  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, outputs);
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([device_context, inputs, outputs, exec_func]() {
      MS_LOG(DEBUG) << "Run device task Add start";
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, inputs);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      // LAUNCH_ACLNN(aclnnMul, device_context, op->stream_id(), x, y, outputs[0]);
      exec_func();
      MS_LOG(DEBUG) << "Run device task end";
    }));
}

// at::Tensor npu_moe_finalize_routing(const at::Tensor &expanded_permuted_rows, const c10::optional<at::Tensor> &skip1,
//                                     const c10::optional<at::Tensor> &skip2, const c10::optional<at::Tensor> &bias,
//                                     const c10::optional<at::Tensor> &scales, const at::Tensor
//                                     &expanded_src_to_dst_row, const c10::optional<at::Tensor> &expert_for_source_row,
//                                     const c10::optional<int64_t> drop_pad_mode)
BaseTensorPtr npu_moe_finalize_routing_v2(
  const BaseTensorPtr &expanded_permuted_rows, const std::optional<BaseTensorPtr> &skip1,
  const std::optional<BaseTensorPtr> &skip2, const std::optional<BaseTensorPtr> &bias,
  const std::optional<BaseTensorPtr> &scales, const BaseTensorPtr &expanded_src_to_dst_row,
  const std::optional<BaseTensorPtr> &expert_for_source_row, const std::optional<int64_t> drop_pad_mode) {
  auto stream_id = PyBoostUtils::cur_stream_id();
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  BaseTensorPtrList inputs = {expanded_permuted_rows};
  if (skip1.has_value()) {
    inputs.emplace_back(skip1.value());
  }
  if (skip2.has_value()) {
    inputs.emplace_back(skip2.value());
  }
  if (bias.has_value()) {
    inputs.emplace_back(bias.value());
  }
  if (scales.has_value()) {
    inputs.emplace_back(scales.value());
  }
  inputs.emplace_back(expanded_src_to_dst_row);
  if (expert_for_source_row.has_value()) {
    inputs.emplace_back(expert_for_source_row.value());
  }
  int64_t mode = drop_pad_mode.value_or(0);
  BaseTensorPtr result;
  if (!scales.has_value()) {
    result = std::make_shared<BaseTensor>(expanded_permuted_rows->data_type(), expanded_permuted_rows->shape());
  } else {
    ShapeVector out_shape = {scales.value()->shape()[0], expanded_permuted_rows->shape()[1]};
    // output_size.push_back(scales.value()->shape[0]);
    // output_size.push_back(expanded_permuted_rows->shape()[1]);
    // result = npu_preparation::apply_tensor_without_format(output_size, expanded_permuted_rows.options());
    result = std::make_shared<BaseTensor>(expanded_permuted_rows->data_type(), out_shape);
  }
  CustomPyboostExecutor("aclnnMoeFinalizeRoutingV2", inputs, {result}, [=]() {
    LAUNCH_ACLNN(aclnnMoeFinalizeRoutingV2, device_context, stream_id, expanded_permuted_rows, expanded_src_to_dst_row,
                 skip1, skip2, bias, scales, expert_for_source_row, mode, result);
  });
  return result;
}
}  // namespace mindspore::kernel::pyboost

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_moe_finalize_routing", &mindspore::kernel::pyboost::npu_moe_finalize_routing_v2, "npu_moe_finalize",
        pybind11::arg("expanded_permuted_rows"), pybind11::arg("skip1"), pybind11::arg("skip2"), pybind11::arg("bias"),
        pybind11::arg("scales"), pybind11::arg("expanded_src_to_dst_row"), pybind11::arg("expert_for_source_row"),
        pybind11::arg("drop_pad_mode"));
}
