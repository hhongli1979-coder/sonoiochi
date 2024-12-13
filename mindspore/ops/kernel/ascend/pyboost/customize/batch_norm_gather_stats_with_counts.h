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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BATCH_NORM_GATHER_STATS_WITH_COUNTS_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BATCH_NORM_GATHER_STATS_WITH_COUNTS_H_
#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/batch_norm_gather_stats_with_counts.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class BatchNormGatherStatsWithCountsAscend : public pyboost::BatchNormGatherStatsWithCounts {
 public:
  BatchNormGatherStatsWithCountsAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : BatchNormGatherStatsWithCounts(std::move(primitive), device_context) {}
  ~BatchNormGatherStatsWithCountsAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::tensor::BaseTensorPtr &mean_tensor,
    const mindspore::tensor::BaseTensorPtr &invstd_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &running_mean_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &running_var_tensor, const mindspore::FP32ImmPtr &momentum,
    const mindspore::FP32ImmPtr &eps, const std::optional<mindspore::tensor::BaseTensorPtr> &counts_tensor) override;

  std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr> BatchNormGatherStatsWithCountsAscend::Customize(
    const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor, const BaseTensorPtr &mean_tensor,
    const BaseTensorPtr &invstd_tensor, const std::optional<BaseTensorPtr> &running_mean_tensor,
    const std::optional<BaseTensorPtr> &running_var_tensor, const FP32ImmPtr &momentum, const FP32ImmPtr &eps,
    const std::optional<BaseTensorPtr> &counts_tensor);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BATCH_NORM_GATHER_STATS_WITH_COUNTS_H_
