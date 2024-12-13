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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_ALL_TO_ALL_V_SINGLE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_ALL_TO_ALL_V_SINGLE_H_

#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/dist_comm_all_to_all_v_single.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class DistCommAllToAllVSingleAscend : public pyboost::DistCommAllToAllVSingle {
 public:
  DistCommAllToAllVSingleAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : DistCommAllToAllVSingle(std::move(primitive), device_context) {}
  ~DistCommAllToAllVSingleAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &other_tensor,
                                        const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::StringImmPtr &group,
                                        const mindspore::ValueTuplePtr &send_numel_list,
                                        const mindspore::ValueTuplePtr &recv_numel_list,
                                        const mindspore::Int64ImmPtr &rank_size,
                                        const mindspore::BoolImmPtr &split_sizes_empty) override;

  void DistCommAllToAllVSingleAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &other_tensor,
                                                const BaseTensorPtr &input_tensor, const StringImmPtr &group,
                                                const ValueTuplePtr &send_numel_list,
                                                const ValueTuplePtr &recv_numel_list, const Int64ImmPtr &rank_size,
                                                const BoolImmPtr &split_sizes_empty);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_INNER_COMM_ALL_TO_ALL_V_SINGLE_H_
