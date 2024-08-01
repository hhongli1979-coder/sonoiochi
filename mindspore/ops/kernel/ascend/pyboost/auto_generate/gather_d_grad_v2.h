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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_GATHERDGRADV2_ASCEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_GATHERDGRADV2_ASCEND_H_

#include "kernel/common/pyboost/auto_generate/gather_d_grad_v2.h"
#include "ir/tensor.h"
#include "ir/scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class GatherDGradV2Ascend : public pyboost::GatherDGradV2 {
 public:
  GatherDGradV2Ascend(PrimitivePtr primitive, const DeviceContext *device_context)
      : GatherDGradV2(std::move(primitive), device_context) {}
  ~GatherDGradV2Ascend() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &x_tensor, const Int64ImmPtr &dim, const BaseTensorPtr &index_tensor, const BaseTensorPtr &dout_tensor) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_GATHERDGRADV2_ASCEND_H_
