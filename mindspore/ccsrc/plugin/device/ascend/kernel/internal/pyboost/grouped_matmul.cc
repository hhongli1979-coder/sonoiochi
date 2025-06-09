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

#include "plugin/device/ascend/kernel/internal/pyboost/grouped_matmul.h"

#include "common/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr GroupedMatmul::CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                                    const internal::OutputsImmutableInfoList &outputs) {
  param_.transpose_a = transpose_a_;
  param_.transpose_b = transpose_b_;
  param_.with_bias = with_bias_;
  param_.enable_shuffle = false;  // the real definition is in internal
  param_.enable_dequant = enable_dequant_;
  return internal::CreateGroupedMatmulOp(inputs, outputs, param_, internal::kInternalGroupedMatmulOpName);
}

uint64_t GroupedMatmul::GenerateTilingKey(const std::string &kernel_name, const std::vector<BaseTensorPtr> &inputs) {
  return CalcInternalOpTilingHash(kernel_name, inputs, param_, output_format_);
}

void GroupedMatmul::Call(const std::shared_ptr<pyboost::OpRunner> &op, const BaseTensorPtr &x,
                         const BaseTensorPtr &weight, const std::optional<BaseTensorPtr> &bias,
                         const std::optional<BaseTensorPtr> &scale, const std::optional<BaseTensorPtr> &offset,
                         const std::optional<BaseTensorPtr> &antiquant_scale,
                         const std::optional<BaseTensorPtr> &antiquant_offset,
                         const std::optional<BaseTensorPtr> &group_list, const int64_t &split_item,
                         const int64_t &group_type, const bool &transpose_a, const bool transpose_b) {
  std::vector<BaseTensorPtr> inputs = {x,
                                       weight,
                                       bias.has_value() ? bias.value() : nullptr,
                                       scale.has_value() ? scale.value() : nullptr,
                                       offset.has_value() ? offset.value() : nullptr,
                                       antiquant_scale.has_value() ? antiquant_scale.value() : nullptr,
                                       antiquant_offset.has_value() ? antiquant_offset.value() : nullptr,
                                       group_list.has_value() ? group_list.value() : nullptr};
  std::vector<BaseTensorPtr> outputs = op->outputs();
  internal_inputs_shape_.resize(inputs.size());
  internal_outputs_shape_.resize(outputs.size());
  TransInternalShapes(&internal_inputs_shape_, inputs);
  TransInternalShapes(&internal_outputs_shape_, outputs);

  transpose_a_ = static_cast<bool>(transpose_a);
  transpose_b_ = static_cast<bool>(transpose_b);
  with_bias_ = bias.has_value();
  enable_dequant_ = x->data_type() == kNumberTypeInt8;
  auto device_sync = outputs[0]->device_address();
  auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(device_sync);
  output_format_ = GetFormatFromStrToEnum(device_address->format());

  auto op_key =
    CalcInternalOpApiHash(kernel_name_, inputs, transpose_a_, transpose_b_, with_bias_, enable_dequant_, outputs);
  GetOrCreateKernel(op, inputs, outputs, op_key);
  LAUNCH_INTERNAL(kernel_name_, op, internal_op_, inputs, outputs, tiling_info_);
}
MS_INTERNAL_KERNEL_INFO_FACTORY_REG(GroupedMatmul, internal::kInternalGroupedMatmulOpName, GroupedMatmul);
}  // namespace kernel
}  // namespace mindspore
