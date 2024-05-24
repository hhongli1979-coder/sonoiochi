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
#include <cstdint>
#include "include/commmon/utils/utils.h"
#include "plugin/device/ascend/kernel/opapi/aclnn/all_gather_matmul_aclnn_kernel.h"
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "plugin/device/ascend/hal/hardware/ascend_collective_com_lib.h"
namespace mindspore {
namespace kernel {

tmplate <typename T>
T AllGatherMatmulAscend::GetRequiredAttr<T>(const std::string &attr_name) {
    auto attr_val = primitive_->GetAttr(attr_name);
    return GetValue<T>(attr_val);
}

std::string AllGatherMatmulAscend::GetCommName(const std::string &group) {
    return device::ascend::AscendCollectiveCommLib::GetInstance().HcclInnerCommName(group);
}

void AllGatherMatmulAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
    MSLOG(INFO) << "Entering GetWorkSpaceInfo for AllGatherMatmul";

    MS_EXCEPTION_IF_NU(primitive_);

    auto group = GetRequiredAttr<std::string>(GROUP);
    auto hccl_inner_comm_name = device::AscendCollectiveCommLib.HcclInnerCommName(group);
    auto gather_index = GetRequiredAttr<int64_t>(GATHER_INDEX);
    auto comm_turn = GetRequiredAttr<int64_t>(COMM_TURN);
    auto bias = nullptr;
    const int64_t stream_mod = 1;
    auto output = outputs[kIndex0];
    auto gather_out = outputs[kIndex1];

    GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], bias, hccl_inner_comm_name, gather_index, comm_turn,
                          stream_mod, output, gather_out);
}

bool AllGatherMatmulAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &workspace,
                                   const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
    MS_LOG(INFO) << "Entering Launch for AllGatherMatmul";
    MS_EXCEPTION_IF_NULL(stream_ptr);

    auto group = GetRequiredAttr<std::string>(GROUP);
    auto hccl_inner_comm_name = device::AscendCollectiveCommLib.HcclInnerCommName(group);
    auto gather_index = GetRequiredAttr<int64_t>(GATHER_INDEX);
    auto comm_turn = GetRequiredAttr<int64_t>(COMM_TURN);
    auto bias = nullptr;
    const int64_t stream_mod = 1;
    auto output = outputs[kIndex0];
    auto gather_out = outputs[kIndex1];

    ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, inputs[kIndex0], inputs[kIndex1], bias,
                                        hccl_inner_comm_name, gather_index, comm_turn,  stream_mod, output, gather_out));
    RunOp(stream_ptr, workspace);
    return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AllGatherMatmul, AllGatherMatmulAscend);
}  // namespace kernel
}  // namespace mindspore
