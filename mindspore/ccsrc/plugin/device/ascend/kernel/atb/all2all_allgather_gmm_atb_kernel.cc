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

#include "plugin/device/ascend/kernel/atb/all2all_allgather_gmm_atb_kernel.h"
#include <vector>
#include "atb/infer_op_params.h"

namespace mindspore::kernel {
void All2allAllgatherGmmATBKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                              const std::vector<KernelTensor *> &outputs) {
  uint64_t hash_id = device::ascend::AtbHash();
  if (hash_id != hash_id_) {
    atb::infer::LinearParallelParam param;
    param.type = ALLTOALLVC_ALL_GATHER_GMM;
    param.transWeight = false;
    param.backend = "lcoc";
    param.quantType = QUANT_TYPE_UNDEFINED;
    atb::CreateOperation(param, &op_);
    hash_id_ = hash_id;
  }

  //param_setter_.SetIndex({0, 1, 2, 3, 4, 5, 6, 7}, {0})
  param_setter_.SetIndex({0, 1, 2, 3}, {0})
    .Input(inputs[0])
    .Input(inputs[1])
    .Input(inputs[2])
    .Input(inputs[3])
    //.Input(inputs[4])
    //.Input(inputs[5])
    //.Input(inputs[6])
    //.Input(inputs[7])
    .Output(outputs[0]);
  UpdateWorkspace(device::ascend::GetWorkSpaceSize(op_, param_setter_.variant_pack, param_setter_.stream));
}

bool All2allAllgatherGmmATBKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                                    const std::vector<KernelTensor *> &workspace,
                                                    const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  param_setter_.Update(inputs, outputs);
  device::ascend::Launch(op_, param_setter_.variant_pack, workspace[0]->device_ptr(), workspace_size_list_, stream_ptr);
  return true;
}

MS_ATB_KERNEL_FACTORY_REG(All2allAllgatherGmm, All2allAllgatherGmmATBKernelMod);
}  // namespace mindspore::kernel