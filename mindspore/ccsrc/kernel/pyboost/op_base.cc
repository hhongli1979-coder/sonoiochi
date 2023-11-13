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

#include "kernel/pyboost/op_base.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

void Op::DoGrad() {
  MS_EXCEPTION_IF_NULL(grad_func_);
  grad_func_();
}

const tensor::TensorPtr &Op::output(const size_t &idx) {
  if (idx >= outputs_.size()) {
    MS_LOG(EXCEPTION) << "idx is out of bounds, idx:" << idx << ", outputs_.size():" << outputs_.size();
  }
  return outputs_[idx];
}

std::vector<KernelTensor *> Op::GetOutputKernelTensors() {
  std::vector<KernelTensor *> output_kernel_tensors;
  size_t out_size = outputs_.size();
  output_kernel_tensors.reserve(out_size);
  if (out_size == 1) {
    (void)output_kernel_tensors.emplace_back(GetKernelTensor(output_abs_, outputs_[kIndex0]).get());
  }
  if (out_size > 1) {
    auto abs_seq = output_abs_->cast<abstract::AbstractSequencePtr>();
    MS_EXCEPTION_IF_NULL(abs_seq);
    if (abs_seq->size() != out_size) {
      MS_LOG(EXCEPTION) << "Get out abs size " << abs_seq->size() << " is not equal to output size " << out_size;
    }
    for (size_t i = 0; i < out_size; ++i) {
      (void)output_kernel_tensors.emplace_back(GetKernelTensor(abs_seq->elements()[i], outputs_[i]).get());
    }
  }
  return output_kernel_tensors;
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore