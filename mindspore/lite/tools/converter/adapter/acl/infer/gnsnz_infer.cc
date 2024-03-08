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

#include "tools/converter/adapter/acl/infer/gnsnz_infer.h"
#include <memory>
#include "include/registry/register_kernel_interface.h"
#include "common/log_adapter.h"
#include "tools/converter/adapter/acl/common/acl_types.h"
#include "plugin/device/cpu/kernel/nnacl/op_base.h"

namespace mindspore {
namespace kernel {
namespace {}
std::shared_ptr<KernelInterface> GNSNZInferCreater() {
  std::shared_ptr<KernelInterface> infer = std::make_shared<GNSNZInfer>();
  if (infer == nullptr) {
    MS_LOG(ERROR) << "new custom infer is nullptr";
    return nullptr;
  }
  return infer;
}

Status GNSNZInfer::Infer(std::vector<mindspore::MSTensor> *inputs, std::vector<mindspore::MSTensor> *outputs,
                         const mindspore::schema::Primitive *primitive) {
  MS_LOG(INFO) << "custom infer shape.";
  //  auto &output = (*outputs)[0];
  //  output.SetShape({1, 5, 256, 256});
  return kSuccess;
}
}  // namespace kernel
}  // namespace mindspore
namespace mindspore {
namespace kernel {
REGISTER_CUSTOM_KERNEL_INTERFACE(ACL, GNSNZ, GNSNZInferCreater);
}  // namespace kernel
}  // namespace mindspore
