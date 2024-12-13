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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_BATCH_ISEND_IRECV_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_BATCH_ISEND_IRECV_H_

#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/dist_comm_batch_isend_irecv.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class DistCommBatchIsendIrecvAscend : public pyboost::DistCommBatchIsendIrecv {
 public:
  DistCommBatchIsendIrecvAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : DistCommBatchIsendIrecv(std::move(primitive), device_context) {}
  ~DistCommBatchIsendIrecvAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::ValueTuplePtr &input_tensor_list,
                                        const mindspore::StringImmPtr &group, const mindspore::ValueTuplePtr &op_types,
                                        const mindspore::ValueTuplePtr &remotes_ranks) override;

  void DistCommBatchIsendIrecvAscend::Customize(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &input_tensor,
                                                const StringImmPtr &group, const ValueTuplePtr &op_types,
                                                const ValueTuplePtr &remotes_ranks);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_BATCH_ISEND_IRECV_H_
