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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_GRIDSAMPLER3DGRAD_ASCEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_GRIDSAMPLER3DGRAD_ASCEND_H_

#include <tuple>
#include <memory>
#include "ir/tensor.h"
#include "ir/scalar.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/grid_sampler_3d_grad.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class GridSampler3DGradAscend : public pyboost::GridSampler3DGrad {
 public:
  GridSampler3DGradAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : GridSampler3DGrad(std::move(primitive), device_context) {}
  ~GridSampler3DGradAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &grad_tensor, const mindspore::tensor::BaseTensorPtr &input_x_tensor,
    const mindspore::tensor::BaseTensorPtr &grid_tensor, const mindspore::Int64ImmPtr &interpolation_mode,
    const mindspore::Int64ImmPtr &padding_mode, const mindspore::BoolImmPtr &align_corners,
    const mindspore::ValueTuplePtr &output_mask) override;

  std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr> GridSampler3DGradAscend::Customize(
    const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &grad_tensor, const BaseTensorPtr &input_x_tensor,
    const BaseTensorPtr &grid_tensor, const Int64ImmPtr &interpolation_mode, const Int64ImmPtr &padding_mode,
    const BoolImmPtr &align_corners, const ValueTuplePtr &output_mask);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_GRIDSAMPLER3DGRAD_ASCEND_H_
