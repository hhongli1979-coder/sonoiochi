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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_AVG_POOL1D_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_AVG_POOL1D_H_

#include <memory>

#include "ir/tensor.h"
#include "ir/scalar.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/avg_pool1d.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class AvgPool1DAscend : public pyboost::AvgPool1D {
 public:
  AvgPool1DAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : AvgPool1D(std::move(primitive), device_context) {}
  ~AvgPool1DAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::ValueTuplePtr &kernel_size,
                                        const std::optional<mindspore::ValueTuplePtr> &stride,
                                        const mindspore::ValueTuplePtr &padding, const mindspore::BoolImmPtr &ceil_mode,
                                        const mindspore::BoolImmPtr &count_include_pad) override;

  tensor::BaseTensorPtr AvgPool1DAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                                   const ValueTuplePtr &kernel_size,
                                                   const std::optional<ValueTuplePtr> &stride,
                                                   const ValueTuplePtr &padding, const BoolImmPtr &ceil_mode,
                                                   const BoolImmPtr &count_include_pad);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_AVG_POOL1D_H_
