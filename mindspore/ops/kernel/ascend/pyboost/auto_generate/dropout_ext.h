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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_DROPOUTEXT_ASCEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_DROPOUTEXT_ASCEND_H_

#include "kernel/common/pyboost/auto_generate/dropout_ext.h"
#include "ir/tensor.h"
#include "ir/scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class DropoutExtAscend : public pyboost::DropoutExt {
 public:
  DropoutExtAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : DropoutExt(std::move(primitive), device_context) {}
  ~DropoutExtAscend() = default;

  std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> Call(const BaseTensorPtr &input_tensor, const FP32ImmPtr &p, const BaseTensorPtr &seed_tensor, const BaseTensorPtr &offset_tensor) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_DROPOUTEXT_ASCEND_H_
