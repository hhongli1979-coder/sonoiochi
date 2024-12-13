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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ISCLOSE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ISCLOSE_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/isclose.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class IsCloseAscend : public pyboost::IsClose {
 public:
  IsCloseAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : IsClose(std::move(primitive), device_context) {}
  ~IsCloseAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::tensor::BaseTensorPtr &other_tensor,
                                        const mindspore::FP32ImmPtr &rtol, const mindspore::FP32ImmPtr &atol,
                                        const mindspore::BoolImmPtr &equal_nan) override;

  tensor::BaseTensorPtr IsCloseAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                                 const BaseTensorPtr &other_tensor, const FP32ImmPtr &rtol,
                                                 const FP32ImmPtr &atol, const BoolImmPtr &equal_nan);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ISCLOSE_H_
