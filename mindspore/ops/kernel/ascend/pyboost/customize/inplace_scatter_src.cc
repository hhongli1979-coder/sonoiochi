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

#include <memory>
#include "kernel/ascend/pyboost/customize/inplace_scatter_src.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr InplaceScatterSrcAscend::Call(const mindspore::tensor::BaseTensorPtr &input_tensor,
                                                               const mindspore::Int64ImmPtr &dim,
                                                               const mindspore::tensor::BaseTensorPtr &index_tensor,
                                                               const mindspore::tensor::BaseTensorPtr &src_tensor) {
  ProfileTrackerTask();
  ThrowExpectionWhenInternalOverlap(input_tensor);
  InplaceScatterSrcAscend::Customize(get_op(), input_tensor, dim, index_tensor, src_tensor);
  get_op()->CreateOutputSimpleInfoForView();
  ProfileTrackerInput(input_tensor, dim, index_tensor, src_tensor);
  ProfileTrackerOutput(outputs_[0]);
  return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, InplaceScatterSrc);
tensor::BaseTensorPtr InplaceScatterSrcAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                         const BaseTensorPtr &input_tensor, const Int64ImmPtr &dim,
                                                         const BaseTensorPtr &index_tensor,
                                                         const BaseTensorPtr &src_tensor) {
  MS_LOG(DEBUG) << "Call InplaceScatterSrc start";
  // No need to call infer
  // forbid complex support: grad backward use aclnnGather which not supports complex
  if (!input_tensor->used_in_bprop_graph()) {
    TypeId input_type = input_tensor->Dtype()->type_id();
    if ((input_type == kNumberTypeComplex) || (input_type == kNumberTypeComplex64) ||
        (input_type == kNumberTypeComplex128)) {
      MS_EXCEPTION(RuntimeError)
        << "Complex Type is forbidden because the grad operation 'Gather' does not supports complex type";
    }
  }
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor, index_tensor, src_tensor);
  op->set_outputs({input_tensor});

  auto dim_imm = GetValue<int64_t>(dim);

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, dim_imm, index_tensor, src_tensor]() {
      MS_LOG(DEBUG) << "Run device task InplaceScatterSrc start";
      auto device_context = op->device_context();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor, index_tensor, src_tensor);
      const int64_t reduce = 0;  // reduce none
      LAUNCH_ACLNN(aclnnInplaceScatter, device_context, op->stream_id(), input_tensor, dim_imm, index_tensor,
                   src_tensor, reduce);
      MS_LOG(DEBUG) << "Run device task InplaceScatterSrc end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
