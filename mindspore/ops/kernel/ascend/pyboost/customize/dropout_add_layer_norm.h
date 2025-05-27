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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DROPOUT_ADD_LAYER_NORM_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DROPOUT_ADD_LAYER_NORM_H_

#include <vector>
#include <memory>

#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::BaseTensorPtr> DropoutAddLayerNormAscendCustomize(const std::shared_ptr<OpRunner> &op,
  const BaseTensorPtr &x0, const BaseTensorPtr &weight, const BaseTensorPtr &seed, const BaseTensorPtr &offset,
  const std::optional<BaseTensorPtr> &residual, const std::optional<BaseTensorPtr> &bias,
  const std::optional<BaseTensorPtr> &rowscale, const std::optional<BaseTensorPtr> &layerscale,
  const FP32ImmPtr &dropout_p_imm, const FP32ImmPtr &epsilon_imm, const BoolImmPtr &prenorm_imm,
  const BoolImmPtr &residual_in_fp32_imm, const BoolImmPtr &return_dropout_mask_imm);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DROPOUT_ADD_LAYER_NORM_H_
