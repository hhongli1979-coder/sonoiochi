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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SCALED_DOT_PRODUCT_ATTENTION_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SCALED_DOT_PRODUCT_ATTENTION_H_

#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void ScaledDotProductAttentionAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &query_tensor,
                                              const BaseTensorPtr &key_tensor, const BaseTensorPtr &value_tensor,
                                              const std::optional<BaseTensorPtr> &attn_mask_tensor,
                                              const FP32ImmPtr &dropout_p, const BoolImmPtr &is_causal,
                                              const std::optional<FP32ImmPtr> &scale);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SCALED_DOT_PRODUCT_ATTENTION_H_
