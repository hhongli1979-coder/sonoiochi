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
#include "kernel/ascend/opapi/aclnn/inner_index_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
constexpr size_t kInnerIndexMinNum = 2;

std::vector<KernelTensor *> InnerIndexAscend::GetInnerIndexRealInputs(const std::vector<KernelTensor *> &inputs) {
  if (MS_UNLIKELY(inputs.size() < kInnerIndexMinNum)) {
    MS_LOG(EXCEPTION) << "For 'InnerIndex', inputs should be 2 at least, bug got " << inputs.size();
  }
  std::vector<KernelTensor *> tensors(kIndex1, inputs.end());
  if (inputs.size() == kInnerIndexMinNum) {
    // tuple 时
    tuple_tensors_ = transform::ConvertKernelTensor<std::vector<KernelTensorPtr>>(inputs[kIndex1]);
    tensors.clear();
    std::transform(tuple_tensors_.begin(), tuple_tensors_.end(), std::back_inserter(tensors),
                   [](const KernelTensorPtr &tensor) -> KernelTensor * { return tensor.get(); });
  }
  // infer在哪里？
  // 处理 9 个零
  std::vector<KernelTensor *> new_tensors;
  for(auto tensor : tensors){
    auto shape = tensor->Getshape()->GetShapeVector();
    if (shape.size() == 9 && std::all_of(shape.begin(), shape.end(), [](int i) { return i == 0; })) {
      auto type_id = tensor->GetType()->type_id();
      std::vector<int64_t> empty_shape({0});
      result.push_back(transform::ConvertKernelTensor<type_id>(empty_shape));
    } else {
      result.push_back(tensor);
    }
  }
  return new_tensors;
}

void InnerIndexAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  auto indices = GetInnerIndexRealInputs(inputs);
  GetWorkspaceForResize(inputs[kIndex0], indices, outputs[kIndex0]);
}

bool InnerIndexAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto indices = GetInnerIndexRealInputs(inputs);
  RunOp(stream_ptr, workspace, inputs[kIndex0], indices, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(InnerIndex, InnerIndexAscend);
}  // namespace kernel
}  // namespace mindspore

    