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

#include "plugin/device/cpu/kernel/custom/customv2_cpu_kernel.h"
#include "mindspore/ccsrc/frontend/operator/custom/runner_setter.h"
#include "ms_extension/common/utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr auto kCustomGraphRunner = "custom_graph_runner";
}

bool CustomV2CpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "Start";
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
  MS_LOG(ERROR) << "End";
  return true;
}
bool CustomV2CpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &workspace,
                                  const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "Start";
  runner_->SetKernelTensorInputs(inputs);
  // TODO(jiaorui) for test
  //  runner_->SetKernelTensorOutputs(outputs);
  runner_->LaunchKernel();
  MS_LOG(ERROR) << "End";
  return true;
}
int CustomV2CpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "Start";
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  runner_->SetKernelTensorInputs(inputs);
  runner_->SetKernelTensorOutputs(outputs);
  auto ws_size = runner_->CalcWorkspace();
  if (ws_size != 0) {
    std::vector<size_t> workspace_size_list = {ws_size};
    SetWorkspaceSizeList(workspace_size_list);
  }
  MS_LOG(ERROR) << "End";
  return static_cast<int>(KRET_OK);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CustomV2, CustomV2CpuKernelMod);

}  // namespace kernel
}  // namespace mindspore