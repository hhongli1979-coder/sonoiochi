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

#include "plugin/device/gpu/kernel/pyboost/customize/conv_2d.h"
#include "kernel/pyboost/customize/op_common.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
// tensor::TensorPtr Conv2DGPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
//                                      const TensorPtr &weight_tensor, const Int64ImmPtr &out_channel,
//                                      const ValueTuplePtr &kernel_size, const Int64ImmPtr &mode,
//                                      const Int64ImmPtr &pad_mode, const ValueTuplePtr &pad, const ValueTuplePtr
//                                      &stride, const ValueTuplePtr &dilation, const Int64ImmPtr &group, const
//                                      Int64ImmPtr &data_format, const std::optional<TensorPtr> &bias_tensor) {

tensor::TensorPtr Conv2DGPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
                                     const TensorPtr &weight_tensor, const TensorPtr &bias_tensor,
                                     const Int64ImmPtr &out_channel, const ValueTuplePtr &kernel_size,
                                     const Int64ImmPtr &mode, const Int64ImmPtr &pad_mode, const ValueTuplePtr &pad,
                                     const ValueTuplePtr &stride, const ValueTuplePtr &dilation,
                                     const Int64ImmPtr &group, const Int64ImmPtr &data_format) {
  MS_LOG(DEBUG) << "Call start";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
