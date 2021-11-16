/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/executor/all_to_all_dynamic_kernel.h"

#include <vector>
#include "hccl/hcom.h"
#include "runtime/hccl_adapter/all_to_all_v_calc_param.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/hccl_adapter/hccl_adapter.h"
#include "runtime/device/kernel_runtime.h"
#include "runtime/mem.h"

namespace mindspore {
namespace device {
namespace ascend {

inline void FreeParam(void **mem) {
  if (mem == nullptr || *mem == nullptr) {
    return;
  }
  rtError_t rt_ret = rtFree(*mem);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtFree failed, ret = " << rt_ret;
  }
  *mem = nullptr;
}

template <class T>
inline void UpdateParam(const std::vector<T> &vec, void **mem) {
  MS_EXCEPTION_IF_NULL(mem);
  if (vec.empty()) {
    return;
  }
  rtError_t rt_ret = rtMalloc(mem, vec.size() * sizeof(T), RT_MEMORY_HBM);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtMalloc failed, ret = " << rt_ret;
  }

  rt_ret = rtMemcpy(*mem, vec.size() * sizeof(T), vec.data(), vec.size() * sizeof(T), RT_MEMCPY_HOST_TO_DEVICE);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtMemcpy failed, ret = " << rt_ret;
  }
}

void AllToAllDynamicKernel::CalcOpParam() {
  auto cnode = cnode_ptr_.lock();
  MS_EXCEPTION_IF_NULL(cnode);
  mindspore::hccl::AllToAllvCalcParam calc(cnode, rank_size_);
  calc.CalcOpParam();
  auto send_counts = calc.GetSendCounts();
  auto recv_counts = calc.GetRecvCounts();
  auto sdispls = calc.GetSendDispls();
  auto rdispls = calc.GetRecvDispls();
  UpdateParam(send_counts, &send_counts_);
  UpdateParam(recv_counts, &recv_counts_);
  UpdateParam(sdispls, &sdispls_);
  UpdateParam(rdispls, &rdispls_);
}
void AllToAllDynamicKernel::UpdateArgs() {
  if (!is_dynamic_shape_) {
    MS_LOG(INFO) << "Not Dynamic Shape";
    return;
  }
  auto cnode = cnode_ptr_.lock();
  MS_EXCEPTION_IF_NULL(cnode);
  MS_LOG(INFO) << "Start to UpdateArgs. Node info: " << cnode->DebugString();
  auto kernel_mod = AnfAlgo::GetKernelMod(cnode);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  // Update input, output, count
  AddressPtrList kernel_inputs;
  AddressPtrList kernel_workspaces;
  AddressPtrList kernel_outputs;
  KernelRuntime::GenLaunchArgs(*kernel_mod, cnode, &kernel_inputs, &kernel_workspaces, &kernel_outputs);
  if (kernel_inputs.empty() || kernel_outputs.empty()) {
    MS_LOG(EXCEPTION) << "Inputs or outputs is empty. Node info: " << cnode->DebugString();
  }
  auto input0 = kernel_inputs.at(0);
  auto output0 = kernel_outputs.at(0);
  MS_EXCEPTION_IF_NULL(input0);
  MS_EXCEPTION_IF_NULL(output0);

  // Update Hccl input and output
  input_ptr_ = input0->addr;
  output_ptr_ = output0->addr;

  // Update Param
  CalcOpParam();
}
void AllToAllDynamicKernel::Execute() {
  auto cnode = cnode_ptr_.lock();
  MS_EXCEPTION_IF_NULL(cnode);
  MS_LOG(INFO) << "Start Execute: " << cnode->DebugString();
  ::HcomAllToAllVParams params{input_ptr_,   send_counts_, sdispls_,   data_type_,    output_ptr_,
                               recv_counts_, rdispls_,     data_type_, group_.c_str()};
  auto callback = [this](HcclResult status) {
    if (status != HCCL_SUCCESS) {
      MS_LOG(ERROR) << "HcomExecEnqueueAllToAll failed, ret:" << status;
    }
    std::lock_guard<std::mutex> lock(this->hccl_mutex_);
    this->cond_.notify_all();
    MS_LOG(INFO) << "HcomExecEnqueueAllToAll callback success.";
  };

  auto hccl_ret = hccl::HcclAdapter::GetInstance().HcclExecAllToAllv(params, callback);
  if (hccl_ret != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call HcomExecEnqueueAllToAll failed, node info: " << cnode->DebugString();
  }

  std::unique_lock<std::mutex> ulock(hccl_mutex_);
  cond_.wait(ulock);
  MS_LOG(INFO) << "Execute " << cnode->DebugString() << " success";
}
void AllToAllDynamicKernel::PostExecute() {
  FreeParam(&send_counts_);
  FreeParam(&recv_counts_);
  FreeParam(&sdispls_);
  FreeParam(&rdispls_);
}

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
