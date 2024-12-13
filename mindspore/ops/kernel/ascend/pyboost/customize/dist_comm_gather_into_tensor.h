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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DIST_COMM_GATHER_INTO_TENSOR_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DIST_COMM_GATHER_INTO_TENSOR_H_

#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/dist_comm_gather_into_tensor.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class DistCommGatherIntoTensorAscend : public pyboost::DistCommGatherIntoTensor {
 public:
  DistCommGatherIntoTensorAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : DistCommGatherIntoTensor(std::move(primitive), device_context) {}
  ~DistCommGatherIntoTensorAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &other_tensor,
                                        const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::Int64ImmPtr &rank_size, const mindspore::Int64ImmPtr &dst,
                                        const mindspore::Int64ImmPtr &rank_id,
                                        const mindspore::StringImmPtr &group) override;

  void DistCommGatherIntoTensorAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &other_tensor,
                                                 const BaseTensorPtr &input_tensor, const Int64ImmPtr &rank_size,
                                                 const Int64ImmPtr &dst, const Int64ImmPtr &rank_id,
                                                 const StringImmPtr &group);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DIST_COMM_GATHER_INTO_TENSOR_H_
