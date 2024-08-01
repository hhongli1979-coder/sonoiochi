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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_LAYERNORMGRADEXT_CPU_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_LAYERNORMGRADEXT_CPU_H_

#include "kernel/common/pyboost/auto_generate/layer_norm_grad_ext.h"
#include "ir/tensor.h"
#include "ir/scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class LayerNormGradExtCPU : public pyboost::LayerNormGradExt {
 public:
  LayerNormGradExtCPU(PrimitivePtr primitive, const DeviceContext *device_context)
    : LayerNormGradExt(std::move(primitive), device_context) {}
  ~LayerNormGradExtCPU() = default;

  std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor, const ValueTuplePtr &normalized_shape, const BaseTensorPtr &mean_tensor, const BaseTensorPtr &variance_tensor, const BaseTensorPtr &gamma_tensor, const BaseTensorPtr &beta_tensor) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_LAYERNORMGRADEXT_CPU_H_
