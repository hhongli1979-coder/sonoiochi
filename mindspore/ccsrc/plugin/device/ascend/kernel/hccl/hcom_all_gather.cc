/**
 * Copyright 2019-2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/hccl/hcom_all_gather.h"

#include <string>

#include "include/backend/distributed/collective/collective_manager.h"

namespace mindspore {
namespace kernel {
bool HcomAllGatherKernel::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  bool ret = HcclKernel::Init(inputs, outputs);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Failed to init HcomAllGatherKernel";
  }
#ifdef ENABLE_INTERNAL_KERNELS
  if (use_lccl_) {
    lccl_all_gather_func_ = DlsymFuncObj(AllGather, lowlatency_comm_lib_handle_);
    MS_EXCEPTION_IF_NULL(lccl_all_gather_func_);
  }
#endif
#ifdef ENABLE_ATB
  atb::infer::AllGatherParam param;
  param.rank = distributed::collective::CollectiveManager::instance()->local_rank_id();
  param.rankSize = inputs[kIndex2]->GetOptionalValueWithCheck<int64_t>();
  param.rankRoot = 0;
  param.backend = "lccl";

  uint64_t hash_id = device::ascend::AtbHash(param, op_name_);
  if (hash_id != hash_id_) {
    atb::CreateOperation(param, &op_);
    hash_id_ = hash_id;
  }
  param_setter_.SetIndex({0}, {0}).Input(inputs[0]).Output(outputs[0]);
  UpdateWorkspace(device::ascend::GetWorkSpaceSize(op_, param_setter_.variant_pack, param_setter_.stream));
  // enable_atb = LaunchAtbSync("all_gather", &param, op->device_context(), op->stream_id(), {input_tensor}, {op->output(0)});
#endif
  return true;
}

bool HcomAllGatherKernel::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                 const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_LOG(DEBUG) << "HcomAllGather launch";
  if (inputs.empty() || outputs.empty() || hccl_data_type_list_.empty()) {
    MS_LOG(ERROR) << "Invalid AllGather input, output or data type size(" << inputs.size() << ", " << outputs.size()
                  << ", " << hccl_data_type_list_.size() << ").";
    return false;
  }
  MS_EXCEPTION_IF_NULL(inputs[0]);
  MS_EXCEPTION_IF_NULL(outputs[0]);
  MS_EXCEPTION_IF_NULL(stream_ptr);

#ifdef ENABLE_INTERNAL_KERNELS
  if (use_lccl_) {
    auto lccl_result = lccl_all_gather_func_(lccl_ptr_, inputs[0]->device_ptr(), outputs[0]->device_ptr(), hccl_count_,
                                             hccl_data_type_list_[0], stream_ptr);
    if (lccl_result != Lcal::LCAL_SUCCESS) {
      MS_LOG(EXCEPTION) << "LCCL AllGather failed.";
    }
    return true;
  } else {
    auto comm_lib = distributed::collective::CollectiveManager::instance()->device_comm_lib();
    return comm_lib->AllGather(inputs[0]->device_ptr(), outputs[0]->device_ptr(), hccl_count_, inputs[0]->dtype_id(),
                               group_, stream_ptr);
  }
#else
#ifdef ENABLE_ATB
  param_setter_.Update(inputs, outputs);
  device::ascend::Launch(op_, param_setter_.variant_pack, workspace[0]->device_ptr(), workspace_size_list_, stream_ptr);
#endif
  auto comm_lib = distributed::collective::CollectiveManager::instance()->device_comm_lib();
  return comm_lib->AllGather(inputs[0]->device_ptr(), outputs[0]->device_ptr(), hccl_count_, inputs[0]->dtype_id(),
                             group_, stream_ptr);
#endif
}
}  // namespace kernel
}  // namespace mindspore
