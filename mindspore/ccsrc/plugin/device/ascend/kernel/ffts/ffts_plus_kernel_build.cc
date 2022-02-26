/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/ffts/ffts_plus_kernel_build.h"

#include <string>
#include <memory>
#include "plugin/device/ascend/kernel/ffts/ffts_plus_manual_mod.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {
KernelModPtr FftsPlusOpBuild(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  std::string op_name = AnfAlgo::GetCNodeName(anf_node);
  MS_LOG(INFO) << "FftsPlus op [" << op_name << "]";
  auto kernel_mod = std::make_shared<FftsPlusManualMod>(anf_node);
  if (kernel_mod == nullptr) {
    MS_LOG(ERROR) << "FftsPlus can't find Kernel[" << op_name << "]";
    return nullptr;
  }

  return kernel_mod;
}
}  // namespace kernel
}  // namespace mindspore
