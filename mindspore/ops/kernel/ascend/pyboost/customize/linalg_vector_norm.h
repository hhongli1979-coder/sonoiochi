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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LINALG_VECTOR_NORM_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LINALG_VECTOR_NORM_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/linalg_vector_norm.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class LinalgVectorNormAscend : public pyboost::LinalgVectorNorm {
 public:
  LinalgVectorNormAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : LinalgVectorNorm(std::move(primitive), device_context) {}
  ~LinalgVectorNormAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &x_tensor,
                                        const mindspore::FP32ImmPtr &ord,
                                        const std::optional<mindspore::ValueTuplePtr> &dim,
                                        const mindspore::BoolImmPtr &keepdim,
                                        const std::optional<mindspore::Int64ImmPtr> &dtype) override;

  void LinalgVectorNormAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x_tensor,
                                         const FP32ImmPtr &ord, const std::optional<ValueTuplePtr> &dim,
                                         const BoolImmPtr &keepdim, const std::optional<Int64ImmPtr> &dtype);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LINALG_VECTOR_NORM_H_
