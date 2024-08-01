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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_MAXPOOLWITHMASK_ASCEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_MAXPOOLWITHMASK_ASCEND_H_

#include "kernel/common/pyboost/auto_generate/max_pool_with_mask.h"
#include "ir/tensor.h"
#include "ir/scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class MaxPoolWithMaskAscend : public pyboost::MaxPoolWithMask {
 public:
  MaxPoolWithMaskAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : MaxPoolWithMask(std::move(primitive), device_context) {}
  ~MaxPoolWithMaskAscend() = default;

  std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> Call(const BaseTensorPtr &x_tensor, const ValueTuplePtr &kernel_size, const std::optional<ValueTuplePtr> &strides, const ValueTuplePtr &pads, const ValueTuplePtr &dilation, const BoolImmPtr &ceil_mode, const Int64ImmPtr &argmax_type) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_MAXPOOLWITHMASK_ASCEND_H_
