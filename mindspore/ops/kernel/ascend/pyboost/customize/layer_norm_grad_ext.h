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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LAYER_NORM_GRAD_EXT_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LAYER_NORM_GRAD_EXT_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/layer_norm_grad_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class LayerNormGradExtAscend : public pyboost::LayerNormGradExt {
 public:
  LayerNormGradExtAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : LayerNormGradExt(std::move(primitive), device_context) {}
  ~LayerNormGradExtAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &dy_tensor, const mindspore::tensor::BaseTensorPtr &x_tensor,
    const mindspore::ValueTuplePtr &normalized_shape, const mindspore::tensor::BaseTensorPtr &mean_tensor,
    const mindspore::tensor::BaseTensorPtr &variance_tensor, const mindspore::tensor::BaseTensorPtr &gamma_tensor,
    const mindspore::tensor::BaseTensorPtr &beta_tensor, const mindspore::ValueTuplePtr &output_mask) override;

  void LayerNormGradExtAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &dy_tensor,
                                         const BaseTensorPtr &x_tensor, const ValueTuplePtr &normalized_shape,
                                         const BaseTensorPtr &mean_tensor, const BaseTensorPtr &variance_tensor,
                                         const BaseTensorPtr &gamma_tensor, const BaseTensorPtr &beta_tensor,
                                         const ValueTuplePtr &output_mask);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LAYER_NORM_GRAD_EXT_H_
