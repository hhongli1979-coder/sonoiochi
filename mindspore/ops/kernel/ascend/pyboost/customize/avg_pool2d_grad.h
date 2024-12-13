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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_AVG_POOL2D_GRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_AVG_POOL2D_GRAD_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/avg_pool2d_grad.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class AvgPool2DGradAscend : public pyboost::AvgPool2DGrad {
 public:
  AvgPool2DGradAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : AvgPool2DGrad(std::move(primitive), device_context) {}
  ~AvgPool2DGradAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &grad_tensor,
                                        const mindspore::tensor::BaseTensorPtr &image_tensor,
                                        const mindspore::ValueTuplePtr &kernel_size,
                                        const mindspore::ValueTuplePtr &stride, const mindspore::ValueTuplePtr &padding,
                                        const mindspore::BoolImmPtr &ceil_mode,
                                        const mindspore::BoolImmPtr &count_include_pad,
                                        const std::optional<mindspore::Int64ImmPtr> &divisor_override) override;

  tensor::BaseTensorPtr AvgPool2DGradAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &grad,
                                                       const BaseTensorPtr &image, const ValueTuplePtr &kernel_size,
                                                       const ValueTuplePtr &stride, const ValueTuplePtr &padding,
                                                       const BoolImmPtr &ceil_mode, const BoolImmPtr &count_include_pad,
                                                       const std::optional<Int64ImmPtr> &divisor_override);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_AVG_POOL2D_GRAD_H_
