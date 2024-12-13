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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NORMAL_TENSOR_TENSOR_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NORMAL_TENSOR_TENSOR_H_
#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/normal_tensor_tensor.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class NormalTensorTensorAscend : public pyboost::NormalTensorTensor {
 public:
  NormalTensorTensorAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : NormalTensorTensor(std::move(primitive), device_context) {}
  ~NormalTensorTensorAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &mean_tensor,
                                        const mindspore::tensor::BaseTensorPtr &std_tensor,
                                        const mindspore::tensor::BaseTensorPtr &seed_tensor,
                                        const mindspore::tensor::BaseTensorPtr &offset_tensor) override;

  tensor::BaseTensorPtr NormalTensorTensorAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                            const BaseTensorPtr &mean_tensor,
                                                            const BaseTensorPtr &std_tensor, const BaseTensorPtr &seed,
                                                            const BaseTensorPtr &offset);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NORMAL_TENSOR_TENSOR_H_
