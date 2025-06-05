/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_OPS_KERNEL_ASCEND_OPAPI_ACLNN_CUSTOMV2_ACLNN_KERNEL_H_
#define MINDSPORE_CCSRC_OPS_KERNEL_ASCEND_OPAPI_ACLNN_CUSTOMV2_ACLNN_KERNEL_H_
#include <vector>
#include <utility>
#include "ops/base_operator.h"
#include "kernel/ascend/opapi/aclnn_kernel_mod.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "ms_extension/graph/graph_extension.h"

namespace mindspore {
namespace kernel {
namespace customv2 {

using GraphRunner = ms::graph::GraphRunner;
using GraphRunnerPtr = std::shared_ptr<GraphRunner>;
class CustomV2Ascend : public AclnnKernelMod {
 public:
  CustomV2Ascend() : AclnnKernelMod(std::move("CustomV2")) {}
  ~CustomV2Ascend() = default;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

 private:
  GraphRunnerPtr runner_;

};
}  // namespace customv2
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_OPS_KERNEL_ASCEND_OPAPI_ACLNN_CUSTOMV2_ACLNN_KERNEL_H_
