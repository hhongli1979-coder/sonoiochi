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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_EMBEDDINGDENSEBACKWARD_ASCEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_EMBEDDINGDENSEBACKWARD_ASCEND_H_

#include "kernel/common/pyboost/auto_generate/embedding_dense_backward.h"
#include "ir/tensor.h"
#include "ir/scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class EmbeddingDenseBackwardAscend : public pyboost::EmbeddingDenseBackward {
 public:
  EmbeddingDenseBackwardAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : EmbeddingDenseBackward(std::move(primitive), device_context) {}
  ~EmbeddingDenseBackwardAscend() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &grad_tensor, const BaseTensorPtr &indices_tensor, const Int64ImmPtr &num_weights, const std::optional<Int64ImmPtr> &padding_idx, const BoolImmPtr &scale_grad_by_freq) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_EMBEDDINGDENSEBACKWARD_ASCEND_H_
