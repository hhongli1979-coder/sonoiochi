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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_CUSTOMIZE_SEARCHSORTED_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_CUSTOMIZE_SEARCHSORTED_H_
#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/searchsorted.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class SearchSortedCPU : public pyboost::SearchSorted {
 public:
  SearchSortedCPU(PrimitivePtr primitive, const DeviceContext *device_context)
      : SearchSorted(std::move(primitive), device_context) {}
  ~SearchSortedCPU() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &sorted_sequence_tensor,
                                        const mindspore::tensor::BaseTensorPtr &values_tensor,
                                        const std::optional<mindspore::tensor::BaseTensorPtr> &sorter_tensor,
                                        const mindspore::Int64ImmPtr &dtype,
                                        const mindspore::BoolImmPtr &right) override;

  tensor::BaseTensorPtr SearchSortedCPU::Customize(const std::shared_ptr<OpRunner> &op,
                                                   const BaseTensorPtr &sorted_sequence, const BaseTensorPtr &values,
                                                   const std::optional<BaseTensorPtr> &sorter, const Int64ImmPtr &dtype,
                                                   const BoolImmPtr &right);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_PYBOOST_CUSTOMIZE_SEARCHSORTED_H_
