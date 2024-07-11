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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/grouped_matmul.h"
#include "plugin/device/ascend/kernel/pyboost/customize/grouped_matmul.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::BaseTensorPtr> GroupedMatmulAscend::Call(const ValueTuplePtr &x_tensor_list, const ValueTuplePtr &weight_tensor_list, const std::optional<ValueTuplePtr> &bias_tensor_list, const std::optional<ValueTuplePtr> &scale_tensor_list, const std::optional<ValueTuplePtr> &offset_tensor_list, const std::optional<ValueTuplePtr> &antiquant_scale_tensor_list, const std::optional<ValueTuplePtr> &antiquant_offset_tensor_list, const std::optional<BaseTensorPtr> &group_list_tensor, const Int64ImmPtr &split_item, const Int64ImmPtr &group_type) {
    ProfileMemoryInfo();
    GroupedMatmulAscendCustomize(get_op(), x_tensor_list, weight_tensor_list, bias_tensor_list, scale_tensor_list, offset_tensor_list, antiquant_scale_tensor_list, antiquant_offset_tensor_list, group_list_tensor, split_item, group_type);
    return outputs_;
}
MS_REG_PYBOOST_OP(Ascend, GroupedMatmul);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
