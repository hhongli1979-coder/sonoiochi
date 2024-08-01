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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_PYBOOST_COL2IMGRAD_GPU_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_PYBOOST_COL2IMGRAD_GPU_H_

#include "kernel/common/pyboost/auto_generate/col2im_grad.h"
#include "ir/tensor.h"
#include "ir/scalar.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class Col2ImGradGPU : public pyboost::Col2ImGrad {
 public:
  Col2ImGradGPU(PrimitivePtr primitive, const DeviceContext *device_context)
    : Col2ImGrad(std::move(primitive), device_context) {}
  ~Col2ImGradGPU() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const ValueTuplePtr &kernel_size, const ValueTuplePtr &dilation, const ValueTuplePtr &padding, const ValueTuplePtr &stride) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_PYBOOST_COL2IMGRAD_GPU_H_
