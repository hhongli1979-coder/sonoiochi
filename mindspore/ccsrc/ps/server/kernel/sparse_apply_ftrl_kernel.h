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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_APPLY_MOMENTUM_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_APPLY_MOMENTUM_KERNEL_H_

#include <vector>
#include <memory>
#include "ps/common/common.h"
#include "backend/kernel_compiler/cpu/sparse_apply_ftrl_cpu_kernel.h"
#include "ps/server/kernel/optimizer_kernel.h"

namespace mindspore {
namespace ps {
using kernel::SparseApplyFtrlCPUKernel;
template <typename T, typename S>
class SparseApplyFtrlKernel : public SparseApplyFtrlCPUKernel, public OptimizerKernel {
 public:
  SparseApplyFtrlKernel() = default;
  ~SparseApplyFtrlKernel() override = default;
  void InitKernel(const CNodePtr &cnode) override {
    MS_EXCEPTION_IF_NULL(cnode);
    std::vector<size_t> var_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 0);
    std::vector<size_t> accum_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 1);
    std::vector<size_t> linear_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 2);
    std::vector<size_t> grad_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 3);
    std::vector<size_t> indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 4);
    if (!IsSameShape(var_shape, accum_shape)) {
      MS_LOG(EXCEPTION) << "var and accum should have the same shape";
    }
    if (!IsSameShape(var_shape, linear_shape)) {
      MS_LOG(EXCEPTION) << "var and linear should have the same shape";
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
      MS_LOG(EXCEPTION) << "indices must be a 1D vector";
    }
    indices_size_ = indices_shape[0];
    if (grad_shape[0] != indices_size_) {
      MS_LOG(EXCEPTION) << "The first dimension of grad shape must be equal to indices";
    }
    lr_ = AnfAlgo::GetNodeAttr<float>(cnode, "lr");
    if (lr_ <= 0) {
      MS_LOG(EXCEPTION) << "lr should be a positive scalar";
    }
    l1_ = AnfAlgo::GetNodeAttr<float>(cnode, "l1");
    if (l1_ < 0) {
      MS_LOG(EXCEPTION) << "l1 should be a non-negative scalar";
    }
    l2_ = AnfAlgo::GetNodeAttr<float>(cnode, "l2");
    if (l2_ < 0) {
      MS_LOG(EXCEPTION) << "l2 should be a non-negative scalar";
    }
    lr_power_ = AnfAlgo::GetNodeAttr<float>(cnode, "lr_power");
    if (lr_power_ > 0) {
      MS_LOG(EXCEPTION) << "lr_power should be a non-positive scalar";
    }
    indices_data_type_ = AnfAlgo::GetInputDeviceDataType(cnode, 4);

    CPUKernel::InitServerKernelInputOutputSize(cnode);
    if (indices_data_type_ == kNumberTypeInt32) {
      SparseApplyFtrlCPUKernel::InitWorkspaceSize<int>();
    } else {
      SparseApplyFtrlCPUKernel::InitWorkspaceSize<int64_t>();
    }
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return SparseApplyFtrlCPUKernel::Launch(inputs, workspace, outputs);
  }
  void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) { return; }
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_APPLY_MOMENTUM_KERNEL_H_
