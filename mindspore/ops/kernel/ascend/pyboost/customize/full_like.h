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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_FULL_LIKE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_FULL_LIKE_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/full_like.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class FullLikeAscend : public pyboost::FullLike {
 public:
  FullLikeAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : FullLike(std::move(primitive), device_context) {}
  ~FullLikeAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::ScalarPtr &fill_value,
                                        const std::optional<mindspore::Int64ImmPtr> &dtype) override;

  tensor::BaseTensorPtr FullLikeAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                                  const ScalarPtr &fill_value, const std::optional<Int64ImmPtr> &dtype);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_FULL_LIKE_H_
