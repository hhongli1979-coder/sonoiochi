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
#include "kernel/ascend/opapi/aclnn/customv2_aclnn_kernel.h"
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "ms_extension/graph/graph_extension.h"
#include "ms_extension/common/utils.h"
#include "mindspore/ccsrc/frontend/operator/custom/runner_setter.h"

namespace mindspore {
namespace kernel {
namespace customv2 {

bool CustomV2Ascend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                            const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_LOG(WARNING) << "impl launch";
  return true;
}

void CustomV2Ascend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "Start workspace";
  MS_EXCEPTION_IF_NULL(primitive_);
  if (!primitive_->HasAttr("op_name")) {
    MS_LOG(EXCEPTION) << "Can not find custom op name";
  }
  op_type_ = GetValue<std::string>(primitive_->GetAttr("op_name"));

  if (!primitive_->HasAttr(ops::kCustomGraphRunner)) {
    MS_LOG(EXCEPTION) << "Can not find attribute [" << ops::kCustomGraphRunner << "] for custom op " << op_type_;
  }
  auto value = primitive_->GetAttr(ops::kCustomGraphRunner);
  MS_EXCEPTION_IF_NULL(value);
  if (value->isa<ms::graph::RunnerHolder>()) {
    auto holder_value = value->cast<ms::graph::RunnerHolderPtr>();
    runner_ = holder_value->value();
  } else {
    MS_LOG(EXCEPTION) << "Illegal data type " << value->ToString();
  }

  MS_EXCEPTION_IF_NULL(runner_);
  //TODO(jiaorui):
  //  runner_->SetKernelTensorInputs(inputs);
  //  runner_->SetKernelTensorOutputs(outputs);
  auto ws_size = runner_->CalcWorkspace();
  if (ws_size != 0) {
    std::vector<size_t> workspace_size_list = {ws_size};
    SetWorkspaceSizeList(workspace_size_list);
  }
  MS_LOG(ERROR) << "End";
}

MS_ACLNN_KERNEL_FACTORY_REG(CustomV2, CustomV2Ascend);
}  // namespace customv2
}  // namespace kernel
}  // namespace mindspore
