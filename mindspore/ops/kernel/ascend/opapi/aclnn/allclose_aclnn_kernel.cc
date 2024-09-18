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

#include "mindspore/ops/kernel/ascend/opapi/aclnn/allclose_aclnn_kernel.h"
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
void AllCloseAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
    auto rtol = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex2]);
    auto atol = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex3]);
    auto equal_nan = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex4]);
    axis_ = std::vector<int64_t>{};
    keep_dims_ = false;

    const auto &input_shape = inputs[kIndex0]->GetShapeVector();
    input_expand_.SetType(outputs[0]->GetType());
    input_expand_.SetShape(std::make_shared<abstract::TensorShape>(input_shape));

    GetWorkspaceForResizeIsClose(inputs[kIndex0], inputs[kIndex1], rtol, atol, equal_nan, &input_expand_);
    GetWorkspaceForResizeReduceAll(&input_expand_, axis_, keep_dims_, outputs[kIndex0]);
}

bool AllCloseAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                          const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
    MS_EXCEPTION_IF_NULL(stream_ptr);
    auto rtol = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex2]);
    auto atol = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex3]);
    auto equal_nan = transform::ConvertKernelTensor<ScalarPtr>(inputs[kIndex4]);

    // const auto &input_shape = inputs[kIndex0]->GetShapeVector();
    // input_expand_.SetType(outputs[0]->GetType());
    // input_expand_.SetShape(std::make_shared<abstract::TensorShape>(input_shape));
    
    RunOpIsClose(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], rtol, atol, equal_nan, &input_expand_);
    RunOpReduceAll(stream_ptr, workspace, &input_expand_, axis_, keep_dims_, outputs[kIndex0]);
    return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AllClose, AllCloseAscend);
}  // namespace kernel
}  // namespace mindspore
