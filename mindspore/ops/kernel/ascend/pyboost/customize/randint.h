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
#include "kernel/common/pyboost/auto_generate/randint.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class RandIntAscend : public pyboost::RandInt {
 public:
  RandIntAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : RandInt(std::move(primitive), device_context) {}
  ~RandIntAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::Int64ImmPtr &low, const mindspore::Int64ImmPtr &high,
                                        const mindspore::ValueTuplePtr &shape,
                                        const mindspore::tensor::BaseTensorPtr &seed_tensor,
                                        const mindspore::tensor::BaseTensorPtr &offset_tensor,
                                        const std::optional<mindspore::Int64ImmPtr> &dtype) override;

  tensor::BaseTensorPtr RandIntAscend::Customize(const std::shared_ptr<OpRunner> &op, const Int64ImmPtr low,
                                                 const Int64ImmPtr high, const ValueTuplePtr &shape,
                                                 const BaseTensorPtr &seed, const BaseTensorPtr &offset,
                                                 const std::optional<Int64ImmPtr> &dtype);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_RAND_INT_LIKE_H_
