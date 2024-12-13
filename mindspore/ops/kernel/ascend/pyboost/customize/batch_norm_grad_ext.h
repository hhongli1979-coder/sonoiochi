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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BATCH_NORM_GRAD_EXT_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BATCH_NORM_GRAD_EXT_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/batch_norm_grad_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class BatchNormGradExtAscend : public pyboost::BatchNormGradExt {
 public:
  BatchNormGradExtAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : BatchNormGradExt(std::move(primitive), device_context) {}
  ~BatchNormGradExtAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &dout_tensor, const mindspore::tensor::BaseTensorPtr &input_tensor,
    const mindspore::tensor::BaseTensorPtr &weight_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &running_mean_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &running_var_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &saved_mean_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &saved_rstd_tensor, const mindspore::BoolImmPtr &training,
    const mindspore::FP32ImmPtr &eps, const mindspore::ValueTuplePtr &output_mask) override;

  void BatchNormGradExtAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &dout_tensor,
                                         const BaseTensorPtr &input_tensor, const BaseTensorPtr &weight_tensor,
                                         const std::optional<BaseTensorPtr> &running_mean_tensor,
                                         const std::optional<BaseTensorPtr> &runnning_var_tensor,
                                         const std::optional<BaseTensorPtr> &saved_mean_tensor,
                                         const std::optional<BaseTensorPtr> &saved_rstd_tensor,
                                         const BoolImmPtr &training, const FP32ImmPtr &eps,
                                         const ValueTuplePtr &output_mask);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BATCH_NORM_GRAD_EXT_H_
