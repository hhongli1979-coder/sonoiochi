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
#include "backend/kernel_compiler/cpu/apply_momentum_cpu_kernel.h"
#include "ps/common/common.h"
#include "ps/server/kernel/optimizer_kernel.h"
#include "ps/server/kernel/optim_kernel_factory.h"

namespace mindspore {
namespace ps {
using kernel::ApplyMomentumCPUKernel;
template <typename T>
class ApplyMomentumKernel : public ApplyMomentumCPUKernel, public OptimizerKernel {
 public:
  ApplyMomentumKernel() = default;
  ~ApplyMomentumKernel() override = default;
  void InitKernel(const CNodePtr &cnode) override {
    ApplyMomentumCPUKernel::InitKernel(cnode);
    ApplyMomentumCPUKernel::InitServerKernelInputOutputSize(cnode);
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    bool ret = ApplyMomentumCPUKernel::Launch(inputs, workspace, outputs);
    return ret;
  }
  void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    MS_EXCEPTION_IF_NULL(addr_storage);

    auto weight_addr = addr_storage->GenWeightAddrPtr(kernel_node, 0);
    MS_EXCEPTION_IF_NULL(weight_addr);
    addr_storage->AddAddr("weight", weight_addr);

    auto accum_addr = addr_storage->GenWeightAddrPtr(kernel_node, 1);
    MS_EXCEPTION_IF_NULL(accum_addr);
    addr_storage->AddAddr("accum", accum_addr);

    auto lr = AnfAlgo::GetInputNode(kernel_node, 2);
    if (lr->isa<Parameter>()) {
      auto lr_addr = addr_storage->GenWeightAddrPtr(kernel_node, 2);
      MS_EXCEPTION_IF_NULL(lr_addr);
      addr_storage->AddAddr("lr", lr_addr);
    } else {
      auto lr_addr = addr_storage->GenNotWeightAddrPtr<T>(ApplyMomentumCPUKernel::input_size_list_[2]);
      MS_EXCEPTION_IF_NULL(lr_addr);
      addr_storage->AddAddr("lr", lr_addr);
    }

    if (addr_storage->GetAllAddrs().count("grad") == 0) {
      auto grad_addr = addr_storage->GenNotWeightAddrPtr<T>(ApplyMomentumCPUKernel::input_size_list_[3]);
      MS_EXCEPTION_IF_NULL(grad_addr);
      addr_storage->AddAddr("grad", grad_addr);
    }

    auto momentum_addr = addr_storage->GenWeightAddrPtr(kernel_node, 4);
    MS_EXCEPTION_IF_NULL(momentum_addr);
    addr_storage->AddAddr("momentum", momentum_addr);
    return;
  }
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_APPLY_MOMENTUM_KERNEL_H_
