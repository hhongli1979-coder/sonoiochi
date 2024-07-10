/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/pyboost/auto_generate/ffn_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/cpu/kernel/pyboost/pyboost_cpu_custom_kernel_register.h"
#include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr FFNExtCPU::Call(const BaseTensorPtr &x_tensor, const BaseTensorPtr &weight1_tensor, const BaseTensorPtr &weight2_tensor, const std::optional<ValueTuplePtr> &expertTokens, const std::optional<BaseTensorPtr> &bias1_tensor, const std::optional<BaseTensorPtr> &bias2_tensor, const std::optional<BaseTensorPtr> &scale_tensor, const std::optional<BaseTensorPtr> &offset_tensor, const std::optional<BaseTensorPtr> &deqScale1_tensor, const std::optional<BaseTensorPtr> &deqScale2_tensor, const std::optional<BaseTensorPtr> &antiquant_scale1_tensor, const std::optional<BaseTensorPtr> &antiquant_scale2_tensor, const std::optional<BaseTensorPtr> &antiquant_offset1_tensor, const std::optional<BaseTensorPtr> &antiquant_offset2_tensor, const Int64ImmPtr &activation, const Int64ImmPtr &inner_precise) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(x_tensor, weight1_tensor, weight2_tensor, expertTokens, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor, activation, inner_precise);
  
  
  MS_EXCEPTION_IF_NULL(primitive());
  std::pair<bool, KernelAttr> kernel_attr_pair;
  if (output_value_simple_info_ == nullptr) {
    kernel_attr_pair = PyBoostUtils::SelectKernel(input_abs_, output_abs_, device_context_, primitive_->name());
  } else {
    AbstractConverter *abs_converter = &kAbstractConverter;
    kernel_attr_pair = PyBoostUtils::SelectKernel(abs_converter, device_context_, primitive_->name(), output_value_simple_info_, x_tensor, weight1_tensor, weight2_tensor, expertTokens, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor, activation, inner_precise);
  }
  if (kernel_attr_pair.first || op_name() == "Cast") {
    // Create device address for input tensors
    auto op = get_op();
    PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), x_tensor, weight1_tensor, weight2_tensor, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor);
  
    // Create device address for output tensors
    PyBoostUtils::PrepareOpOutputs(device_context_, 0, outputs_);
    
    ProfileMemoryInfo();
  
    // Async
    PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([this, op, x_tensor, weight1_tensor, weight2_tensor, expertTokens, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor, activation, inner_precise]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
  
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x_tensor, weight1_tensor, weight2_tensor, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), x_tensor, weight1_tensor, weight2_tensor, expertTokens, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor, activation, inner_precise);
  
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);
  
      // Launch kernel
      PyBoostUtils::LaunchKernel(primitive(), op->device_context(), input_address_info, output_address_info);
    }));
    MS_LOG(DEBUG) << op_name() << " call end";
    return outputs_[0];
  } else {
    auto &select_kernel = kernel_attr_pair.second;
    const auto &real_x_tensor = PyBoostUtils::CastTensor(x_tensor, select_kernel.input_type()[0].dtype, "CPU");
    const auto &real_weight1_tensor = PyBoostUtils::CastTensor(weight1_tensor, select_kernel.input_type()[1].dtype, "CPU");
    const auto &real_weight2_tensor = PyBoostUtils::CastTensor(weight2_tensor, select_kernel.input_type()[2].dtype, "CPU");
    const auto &real_bias1_tensor = PyBoostUtils::CastTensor(bias1_tensor, select_kernel.input_type()[4].dtype, "CPU");
    const auto &real_bias2_tensor = PyBoostUtils::CastTensor(bias2_tensor, select_kernel.input_type()[5].dtype, "CPU");
    const auto &real_scale_tensor = PyBoostUtils::CastTensor(scale_tensor, select_kernel.input_type()[6].dtype, "CPU");
    const auto &real_offset_tensor = PyBoostUtils::CastTensor(offset_tensor, select_kernel.input_type()[7].dtype, "CPU");
    const auto &real_deqScale1_tensor = PyBoostUtils::CastTensor(deqScale1_tensor, select_kernel.input_type()[8].dtype, "CPU");
    const auto &real_deqScale2_tensor = PyBoostUtils::CastTensor(deqScale2_tensor, select_kernel.input_type()[9].dtype, "CPU");
    const auto &real_antiquant_scale1_tensor = PyBoostUtils::CastTensor(antiquant_scale1_tensor, select_kernel.input_type()[10].dtype, "CPU");
    const auto &real_antiquant_scale2_tensor = PyBoostUtils::CastTensor(antiquant_scale2_tensor, select_kernel.input_type()[11].dtype, "CPU");
    const auto &real_antiquant_offset1_tensor = PyBoostUtils::CastTensor(antiquant_offset1_tensor, select_kernel.input_type()[12].dtype, "CPU");
    const auto &real_antiquant_offset2_tensor = PyBoostUtils::CastTensor(antiquant_offset2_tensor, select_kernel.input_type()[13].dtype, "CPU");
    const auto &op = CREATE_PYBOOST_OP(FFNExt, "CPU");
    (void)op->Call(real_x_tensor, real_weight1_tensor, real_weight2_tensor, expertTokens, real_bias1_tensor, real_bias2_tensor, real_scale_tensor, real_offset_tensor, real_deqScale1_tensor, real_deqScale2_tensor, real_antiquant_scale1_tensor, real_antiquant_scale2_tensor, real_antiquant_offset1_tensor, real_antiquant_offset2_tensor, activation, inner_precise);
    std::vector<TypeId> output_types;
    for (auto &tensor : outputs()) {
      (void)output_types.emplace_back(tensor->data_type());
    }
    const auto &real_output = PyBoostUtils::CastTensor(op->outputs(), output_types, "CPU");
    set_outputs(real_output);
    return outputs_[0];
  }
}
MS_REG_PYBOOST_OP(CPU, FFNExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
