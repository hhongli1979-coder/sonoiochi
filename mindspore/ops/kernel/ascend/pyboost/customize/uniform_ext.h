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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_UNIFORM_EXT_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_UNIFORM_EXT_H_
#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/uniform_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class UniformExtAscend : public pyboost::UniformExt {
 public:
  UniformExtAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : UniformExt(std::move(primitive), device_context) {}
  ~UniformExtAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &tensor_tensor,
                                        const mindspore::ScalarPtr &a, const mindspore::ScalarPtr &b,
                                        const mindspore::tensor::BaseTensorPtr &seed_tensor,
                                        const mindspore::tensor::BaseTensorPtr &offset_tensor) override;

  tensor::BaseTensorPtr UniformExtAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                    const BaseTensorPtr &tensor_tensor, const ScalarPtr &a,
                                                    const ScalarPtr &b, const BaseTensorPtr &seed,
                                                    const BaseTensorPtr &offset);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_UNIFORM_EXT_H_
