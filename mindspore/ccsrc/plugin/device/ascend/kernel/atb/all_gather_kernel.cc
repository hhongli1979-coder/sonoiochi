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

#include "plugin/device/ascend/kernel/atb/all_gather_kernel.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include <vector>

namespace mindspore::kernel {
void HcomAllGatherATBKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  MS_LOG(WARNING) << "liuzihan debug prepare atb";
  atb::infer::AllGatherParam param;
  MS_LOG(WARNING) << "liuzihan debug get local rank id";
  param.rank = distributed::collective::CollectiveManager::instance()->local_rank_id();
  MS_LOG(WARNING) << "liuzihan debug get ranks";
  param.rankSize = distributed::collective::CollectiveManager::instance()->local_rank_size();
  param.rankRoot = 0;
  param.backend = "lccl";
  MS_LOG(WARNING) << "liuzihan debug atb hash";
  uint64_t hash_id = device::ascend::AtbHash(param, op_name_);
  if (hash_id != hash_id_) {
    MS_LOG(WARNING) << "liuzihan debug create atb";
    atb::CreateOperation(param, &op_);
    hash_id_ = hash_id;
  }
  MS_LOG(WARNING) << "liuzihan debug set new shape";
  ShapeVector ori_shape = inputs[0]->GetShapeVector();
  ShapeVector atb_shape = ori_shape;
  atb_shape.push_back(0);
  for (size_t i = atb_shape.size(); i > 0; --i) {
    atb_shape[i] = atb_shape[i - 1];
  }
  atb_shape[0] = param.rankSize;
  outputs[0]->SetShapeVector(atb_shape);
  MS_LOG(WARNING) << "liuzihan debug param setter";
  param_setter_.SetIndex({0}, {0}).Input(inputs[0]).Output(outputs[0]);
  MS_LOG(WARNING) << "liuzihan debug atb get workspace";
  UpdateWorkspace(device::ascend::GetWorkSpaceSize(op_, param_setter_.variant_pack, param_setter_.stream));
}

bool HcomAllGatherATBKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_LOG(WARNING) << "liuzihan debug atb launch";
  param_setter_.Update(inputs, outputs);
  device::ascend::Launch(op_, param_setter_.variant_pack, workspace[0]->device_ptr(), workspace_size_list_, stream_ptr);
  return true;
}
MS_ATB_KERNEL_FACTORY_REG(AllGather, HcomAllGatherATBKernelMod);

}  // namespace mindspore::kernel

// #ifdef ENABLE_ATB
//   MS_LOG(WARNING) << "liuzihan debug prepare atb";
//   // atb::infer::AllGatherParam param;
//   // param.rank = distributed::collective::CollectiveManager::instance()->local_rank_id();
//   // param.rankSize = inputs[kIndex2]->GetOptionalValueWithCheck<int64_t>().value();
//   // param.rankRoot = 0;
//   // param.backend = "lccl";

//   // uint64_t hash_id = device::ascend::AtbHash(param, op_name_);
//   // if (hash_id != hash_id_) {
//   //   atb::CreateOperation(param, &op_);
//   //   hash_id_ = hash_id;
//   // }
//   // param_setter_.SetIndex({0}, {0}).Input(inputs[0]).Output(outputs[0]);
//   // UpdateWorkspace(device::ascend::GetWorkSpaceSize(op_, param_setter_.variant_pack, param_setter_.stream));
//   // enable_atb = LaunchAtbSync("all_gather", &param, op->device_context(), op->stream_id(), {input_tensor}, {op->output(0)});
// #endif

// #ifdef ENABLE_ATB
//   MS_LOG(WARNING) << "liuzihan debug launch atb";
//   // param_setter_.Update(inputs, outputs);
//   // device::ascend::Launch(op_, param_setter_.variant_pack, workspace[0]->device_ptr(), workspace_size_list_, stream_ptr);
// #endif