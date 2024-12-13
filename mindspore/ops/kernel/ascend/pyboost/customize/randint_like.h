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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_RAND_INT_LIKE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_RAND_INT_LIKE_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/randint_like.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class RandIntLikeAscend : public pyboost::RandIntLike {
 public:
  RandIntLikeAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : RandIntLike(std::move(primitive), device_context) {}
  ~RandIntLikeAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::Int64ImmPtr &low, const mindspore::Int64ImmPtr &high,
                                        const mindspore::tensor::BaseTensorPtr &seed_tensor,
                                        const mindspore::tensor::BaseTensorPtr &offset_tensor,
                                        const std::optional<mindspore::Int64ImmPtr> &dtype) override;

  tensor::BaseTensorPtr RandIntLikeAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                     const BaseTensorPtr &tensor_tensor, const Int64ImmPtr low,
                                                     const Int64ImmPtr high, const BaseTensorPtr &seed,
                                                     const BaseTensorPtr &offset,
                                                     const std::optional<Int64ImmPtr> &dtype);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_RAND_INT_LIKE_H_
