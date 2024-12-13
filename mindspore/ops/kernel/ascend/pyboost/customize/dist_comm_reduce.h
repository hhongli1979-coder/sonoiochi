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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DIST_COMM_REDUCE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DIST_COMM_REDUCE_H_

#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/dist_comm_reduce.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class DistCommReduceAscend : public pyboost::DistCommReduce {
 public:
  DistCommReduceAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : DistCommReduce(std::move(primitive), device_context) {}
  ~DistCommReduceAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::StringImmPtr &op_type, const mindspore::Int64ImmPtr &dst,
                                        const mindspore::StringImmPtr &group) override;

  void DistCommReduceAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                       const StringImmPtr &op_type, const Int64ImmPtr &dst, const StringImmPtr &group);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_DIST_COMM_REDUCE_H_
