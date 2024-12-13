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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_IRECV_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_IRECV_H_

#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/inner_comm_irecv.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class InnerCommIrecvAscend : public pyboost::InnerCommIrecv {
 public:
  InnerCommIrecvAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : InnerCommIrecv(std::move(primitive), device_context) {}
  ~InnerCommIrecvAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::Int64ImmPtr &tag, const mindspore::Int64ImmPtr &src,
                                        const mindspore::ValueTuplePtr &shape, const mindspore::StringImmPtr &group,
                                        const mindspore::Int64ImmPtr &dtype) override;

  void InnerCommIrecvAscend::Customize(const std::shared_ptr<OpRunner> &op, const Int64ImmPtr &tag,
                                       const Int64ImmPtr &src, const ValueTuplePtr &shape, const StringImmPtr &group,
                                       const std::optional<Int64ImmPtr> &dtype);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_IRECV_H_
