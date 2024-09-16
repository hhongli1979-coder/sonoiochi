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

#include "kernel/ascend/pyboost/customize/allclose.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "mindapi/base/types.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/common/pyboost/auto_generate/isclose.h"
#include "kernel/common/pyboost/auto_generate/reduce_all.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr AllCloseAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                            const BaseTensorPtr &other_tensor, const FP32ImmPtr &rtol,
                                            const FP32ImmPtr &atol, const BoolImmPtr &equal_nan) {
    MS_LOG(DEBUG) << "AllCloseCustomize start";
    OpRunner::InferOpOutput(op, input_tensor, other_tensor, rtol, atol, equal_nan);
    const auto isclose_op = CREATE_PYBOOST_OP(IsClose, op->device_context()->device_context_key().device_name_);
    auto expand_input_tensor = isclose_op->Call(input_tensor, other_tensor, rtol, atol, equal_nan);

    ValueTuplePtr axis = std::make_shared<ValueTuple>(std::vector<ValuePtr>{});
    auto tuple = axis->cast<ValueTuplePtr>();
    BoolImmPtr keep_dims = std::make_shared<BoolImm>(false);

    const auto reduce_all_op = CREATE_PYBOOST_OP(ReduceAll, op->device_context()->device_context_key().device_name_);
    auto expand_output_tensor = reduce_all_op->Call(expand_input_tensor, tuple, keep_dims);
    op->set_outputs(reduce_all_op->outputs());
    return expand_output_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore