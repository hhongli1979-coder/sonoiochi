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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_UNSTACKEXT_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_UNSTACKEXT_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/unstack_ext.h"
#include "kernel/common/pyboost/auto_generate/unstack_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class UnstackExtAscend : public pyboost::UnstackExt {
 public:
  UnstackExtAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : UnstackExt(std::move(primitive), device_context) {}
  ~UnstackExtAscend() = default;

  std::vector<mindspore::tensor::BaseTensorPtr> Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                                     const mindspore::Int64ImmPtr &dim) override;

  std::vector<tensor::BaseTensorPtr> UnstackExtAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                                 const BaseTensorPtr &x_tensor,
                                                                 const Int64ImmPtr &axis);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_UNSTACKEXT_
