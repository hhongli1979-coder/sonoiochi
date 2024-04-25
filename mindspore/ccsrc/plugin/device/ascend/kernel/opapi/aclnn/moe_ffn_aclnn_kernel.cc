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
#include <string>
#include "plugin/device/ascend/kernel/opapi/aclnn/moe_ffn_aclnn_kernel.h"
#include "transform/graph_ir/op_adapter_base.h"
namespace mindspore {
namespace kernel {
void MoeFFNAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  expertTokens_ = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex1]);
  std::string activation_string = "fastgelu";
  GetWorkspaceForResize(inputs[kIndex0], expertTokens_, inputs[kIndex2], inputs[kIndex3], inputs[kIndex4],
                        inputs[kIndex5], inputs[kIndex6], inputs[kIndex7], inputs[kIndex8], inputs[kIndex9],
                        activation_string, outputs[kIndex0]);
}

bool MoeFFNAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                          const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  std::string activation_string = "fastgelu";
  ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, inputs[kIndex0], expertTokens_, inputs[kIndex2],
                                      inputs[kIndex3], inputs[kIndex4], inputs[kIndex5], inputs[kIndex6],
                                      inputs[kIndex7], inputs[kIndex8], inputs[kIndex9], activation_string,
                                      outputs[kIndex0]));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MoeFFN, MoeFFNAscend);
}  // namespace kernel
}  // namespace mindspore
