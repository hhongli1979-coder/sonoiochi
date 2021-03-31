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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_DENSE_GRAD_ACCUM_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_DENSE_GRAD_ACCUM_KERNEL_H_

#include <memory>
#include <string>
#include <vector>
#include <functional>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "ps/common/common.h"
#include "ps/server/kernel/aggregation_kernel.h"
#include "ps/server/kernel/aggr_kernel_factory.h"

namespace mindspore {
namespace ps {
template <typename T>
class DenseGradAccumKernel : public AggregationKernel {
 public:
  DenseGradAccumKernel() = default;
  ~DenseGradAccumKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override {
    MS_EXCEPTION_IF_NULL(kernel_node);
    std::string cnode_name = AnfAlgo::GetCNodeName(kernel_node);
    if (kNameToIdxMap.count(cnode_name) == 0 || kNameToIdxMap.at(cnode_name).count("inputs") == 0 ||
        kNameToIdxMap.at(cnode_name).at("inputs").count("grad") == 0) {
      MS_LOG(EXCEPTION) << "Can't find index info of grad for kernel " << cnode_name;
      return;
    }
    size_t cnode_grad_idx = kNameToIdxMap.at(cnode_name).at("inputs").at("grad");
    std::vector<size_t> grad_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, cnode_grad_idx);
    size_t grad_size = std::accumulate(grad_shape.begin(), grad_shape.end(), sizeof(T), std::multiplies<size_t>());
    input_size_list_.push_back(grad_size);
    size_t new_grad_size = grad_size;
    input_size_list_.push_back(new_grad_size);
    return;
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    if (accum_cnt_ == 0) {
      int ret = memset_s(inputs[0]->addr, inputs[0]->size, 0x00, inputs[0]->size);
      if (ret != 0) {
        MS_LOG(ERROR) << "memset_s error, errorno(" << ret << ")";
        return false;
      }
    }

    T *grad_addr = reinterpret_cast<T *>(inputs[0]->addr);
    T *new_grad_addr = reinterpret_cast<T *>(inputs[1]->addr);
    for (size_t i = 0; i < inputs[0]->size / sizeof(T); i++) {
      grad_addr[i] += new_grad_addr[i];
    }

    accum_cnt_++;
    if (accum_cnt_ > done_cnt_) {
      MS_LOG(ERROR) << "accum_cnt_ should not be greater than done_cnt_ " << done_cnt_;
      return false;
    }
    if (accum_cnt_ == done_cnt_) {
      for (size_t i = 0; i < inputs[0]->size / sizeof(T); i++) {
        grad_addr[i] /= done_cnt_;
      }
    }
    return true;
  }
  void Reset() { accum_cnt_ = 0; }
  bool Done() { return accum_cnt_ >= done_cnt_; }
  void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    MS_EXCEPTION_IF_NULL(addr_storage);

    if (addr_storage->GetAllAddrs().count("grad") == 0) {
      auto grad_addr = addr_storage->GenNotWeightAddrPtr<T>(input_size_list_[0]);
      MS_EXCEPTION_IF_NULL(grad_addr);
      addr_storage->AddAddr("grad", grad_addr);
    }

    auto new_grad_addr = addr_storage->GenNotWeightAddrPtr<T>(input_size_list_[1]);
    MS_EXCEPTION_IF_NULL(new_grad_addr);
    addr_storage->AddAddr("new_grad", new_grad_addr);
    return;
  }
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_DENSE_GRAD_ACCUM_KERNEL_H_
