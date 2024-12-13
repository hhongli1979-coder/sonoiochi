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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SILENT_CHECK_V3_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SILENT_CHECK_V3_H_

#include <vector>
#include <memory>
#include "ir/scalar.h"
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/silent_check_v3.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class SilentCheckV3Ascend : public pyboost::SilentCheckV3 {
 public:
  SilentCheckV3Ascend(PrimitivePtr primitive, const DeviceContext *device_context)
      : SilentCheckV3(std::move(primitive), device_context) {}
  ~SilentCheckV3Ascend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr,
             mindspore::tensor::BaseTensorPtr>
  Call(const mindspore::tensor::BaseTensorPtr &val_tensor, const mindspore::tensor::BaseTensorPtr &max_tensor,
       const mindspore::tensor::BaseTensorPtr &avg_tensor, const mindspore::tensor::BaseTensorPtr &input_grad_tensor,
       const mindspore::tensor::BaseTensorPtr &step_tensor, const mindspore::tensor::BaseTensorPtr &dst_size_tensor,
       const mindspore::tensor::BaseTensorPtr &dst_stride_tensor,
       const mindspore::tensor::BaseTensorPtr &dst_offset_tensor, const mindspore::FP32ImmPtr &c_thresh_l1,
       const mindspore::FP32ImmPtr &c_thresh_l2, const mindspore::FP32ImmPtr &beta1,
       const mindspore::Int64ImmPtr &npu_asd_detect) override;

  std::vector<tensor::BaseTensorPtr> SilentCheckV3Ascend::Customize(
    const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &val, const BaseTensorPtr &max, const BaseTensorPtr &avg,
    const BaseTensorPtr &input_grad, const BaseTensorPtr &step, const BaseTensorPtr &dst_size,
    const BaseTensorPtr &dst_stride, const BaseTensorPtr &dst_offset, const FloatImmPtr &c_thresh_l1,
    const FloatImmPtr &c_thresh_l2, const FloatImmPtr &beta1, const Int64ImmPtr &npu_asd_detect);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SILENT_CHECK_V3_H_
