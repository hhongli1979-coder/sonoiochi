/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_SPARSE_APPLY_ADAM_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_SPARSE_APPLY_ADAM_KERNEL_H_

#include <vector>
#include <memory>
#include "ps/common/common.h"
#include "backend/kernel_compiler/cpu/sparse_apply_adam_cpu_kernel.h"
#include "ps/server/kernel/optimizer_kernel.h"

namespace mindspore {
namespace ps {
using kernel::SparseApplyAdamCPUKernel;
template <typename T, typename S>
class SparseApplyAdamKernel : public SparseApplyAdamCPUKernel, public OptimizerKernel {
 public:
  SparseApplyAdamKernel() = default;
  ~SparseApplyAdamKernel() override = default;
  void InitKernel(const CNodePtr &cnode) override {
    MS_EXCEPTION_IF_NULL(cnode);
    std::vector<size_t> var_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 0);
    std::vector<size_t> m_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 1);
    std::vector<size_t> v_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 2);
    std::vector<size_t> grad_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 9);
    std::vector<size_t> indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 10);
    if (!IsSameShape(var_shape, m_shape)) {
      MS_LOG(EXCEPTION) << "var and m should have the same shape";
    }
    if (!IsSameShape(var_shape, v_shape)) {
      MS_LOG(EXCEPTION) << "var and v should have the same shape";
    }
    if (var_shape.empty()) {
      MS_LOG(EXCEPTION) << "var must be at least 1D";
    }
    var_first_dim_size_ = var_shape[0];
    for (size_t i = 1; i < var_shape.size(); ++i) {
      if (var_shape[i] != grad_shape[i]) {
        MS_LOG(EXCEPTION) << "The shape of var and grad must equal in dimension " << i;
      }
      var_outer_dim_size_ *= var_shape[i];
    }
    if (indices_shape.size() != 1) {
      MS_LOG(EXCEPTION) << "indices must be 1D";
    }
    indices_size_ = indices_shape[0];
    if (grad_shape[0] != indices_size_) {
      MS_LOG(EXCEPTION) << "The first dimension of grad shape must be equal to indices";
    }
    if (AnfAlgo::HasNodeAttr(USE_NESTEROV, cnode)) {
      use_nesterov_ = AnfAlgo::GetNodeAttr<bool>(cnode, "use_nesterov");
    }
    indices_data_type_ = AnfAlgo::GetPrevNodeOutputInferDataType(cnode, 10);

    CPUKernel::InitServerKernelInputOutputSize(cnode);
    if (indices_data_type_ == kNumberTypeInt32) {
      SparseApplyAdamCPUKernel::InitWorkspaceSize<int>();
    } else {
      SparseApplyAdamCPUKernel::InitWorkspaceSize<int64_t>();
    }
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return SparseApplyAdamCPUKernel::Launch(inputs, workspace, outputs);
  }
  void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) { return; }
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_SPARSE_APPLY_ADAM_KERNEL_H_
