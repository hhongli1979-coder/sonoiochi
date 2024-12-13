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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LIN_SPACE_EXT_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LIN_SPACE_EXT_H_

#include <memory>
#include <vector>
#include "ir/tensor.h"
#include "ir/value.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/lin_space_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class LinSpaceExtAscend : public pyboost::LinSpaceExt {
 public:
  LinSpaceExtAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : LinSpaceExt(std::move(primitive), device_context) {}
  ~LinSpaceExtAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::ScalarPtr &start, const mindspore::ScalarPtr &end,
                                        const mindspore::Int64ImmPtr &steps,
                                        const std::optional<mindspore::Int64ImmPtr> &dtype) override;

  tensor::BaseTensorPtr LinSpaceExtAscend::Customize(const std::shared_ptr<OpRunner> &op, const ScalarPtr &start,
                                                     const ScalarPtr &end, const Int64ImmPtr &steps,
                                                     const std::optional<Int64ImmPtr> &dtype);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_LIN_SPACE_EXT_H_
