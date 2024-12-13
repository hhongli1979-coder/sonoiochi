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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CALL_UPSAMPLE_BILINEAR2D_GRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CALL_UPSAMPLE_BILINEAR2D_GRAD_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/upsample_bilinear2d_grad.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class UpsampleBilinear2DGradAscend : public pyboost::UpsampleBilinear2DGrad {
 public:
  UpsampleBilinear2DGradAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : UpsampleBilinear2DGrad(std::move(primitive), device_context) {}
  ~UpsampleBilinear2DGradAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &dy_tensor,
                                        const mindspore::ValueTuplePtr &input_size,
                                        const std::optional<mindspore::ValueTuplePtr> &output_size,
                                        const std::optional<mindspore::ValueTuplePtr> &scales,
                                        const mindspore::BoolImmPtr &align_corners) override;

  tensor::BaseTensorPtr UpsampleBilinear2DGradAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                                const BaseTensorPtr &gradout_tensor,
                                                                const ValueTuplePtr &input_size,
                                                                const std::optional<ValueTuplePtr> &output_size,
                                                                const std::optional<ValueTuplePtr> &scale_factors,
                                                                const BoolImmPtr &align_corners);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CALL_UPSAMPLE_BILINEAR2D_GRAD_H_
