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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_FED_AVG_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_FED_AVG_KERNEL_H_

#include <memory>
#include <string>
#include <vector>
#include <functional>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "ps/common/common.h"
#include "ps/server/kernel/aggregation_kernel.h"
#include "ps/server/kernel/aggr_kernel_factory.h"
#include "ps/server/collective_handler.h"
#include "ps/server/counter.h"
#include "ps/server/kernel_context.h"

namespace mindspore {
namespace ps {
template <typename T, typename S>
class FedAvgKernel : public AggregationKernel {
 public:
  FedAvgKernel() : participated_(false) {}
  ~FedAvgKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override {
    MS_EXCEPTION_IF_NULL(kernel_node);
    std::string cnode_name = AnfAlgo::GetCNodeName(kernel_node);
    if (kNameToIdxMap.count(cnode_name) == 0 || kNameToIdxMap.at(cnode_name).count("inputs") == 0 ||
        kNameToIdxMap.at(cnode_name).at("inputs").count("weight") == 0) {
      MS_LOG(EXCEPTION) << "Can't find index info of weight for kernel " << cnode_name;
      return;
    }
    cnode_weight_idx_ = kNameToIdxMap.at(cnode_name).at("inputs").at("weight");
    std::vector<size_t> weight_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, cnode_weight_idx_);
    size_t weight_size =
      std::accumulate(weight_shape.begin(), weight_shape.end(), sizeof(T), std::multiplies<size_t>());
    size_t new_weight_size = weight_size;

    input_size_list_.push_back(weight_size);
    input_size_list_.push_back(sizeof(size_t));
    input_size_list_.push_back(new_weight_size);
    input_size_list_.push_back(sizeof(size_t));

    auto weight_node =
      AnfAlgo::VisitKernelWithReturnType(AnfAlgo::GetInputNode(kernel_node, cnode_weight_idx_), 0).first;
    MS_EXCEPTION_IF_NULL(weight_node);
    name_ = cnode_name + "." + weight_node->fullname_with_scope();
    MS_LOG(INFO) << "Register counter for " << name_;
    auto first_cnt_handler = [&](std::shared_ptr<MessageHandler>) {
      std::unique_lock<std::mutex> lock(weight_mutex_);
      if (!participated_) {
        ClearWeightAndDataSize();
      }
    };
    auto last_cnt_handler = [&](std::shared_ptr<MessageHandler>) {
      T *weight_addr = reinterpret_cast<T *>(weight_addr_->addr);
      size_t weight_size = weight_addr_->size;
      S *data_size_addr = reinterpret_cast<S *>(data_size_addr_->addr);
      if (!CollHandler::GetInstance().CollAllReduce<T>(weight_addr, weight_addr, weight_size / sizeof(T))) {
        MS_LOG(ERROR) << "Federated average allreduce failed.";
        return;
      }
      if (!CollHandler::GetInstance().CollAllReduce<S>(data_size_addr, data_size_addr, 1)) {
        MS_LOG(ERROR) << "Federated average allreduce failed.";
        return;
      }
      KernelContext::GetInstance().put_value(kCtxFedAvgTotalDataSize, data_size_addr[0]);
      for (size_t i = 0; i < weight_size / sizeof(T); i++) {
        weight_addr[i] /= data_size_addr[0];
      }
      done_ = true;
      Counter::GetInstance().ResetCount(name_);
      return;
    };
    Counter::GetInstance().RegisterCounter(name_, done_cnt_, {first_cnt_handler, last_cnt_handler});
    return;
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    std::unique_lock<std::mutex> lock(weight_mutex_);
    // The weight and new_weight values should be multiplied by clients already, so we don't need to do multiplication
    // again.
    T *weight_addr = reinterpret_cast<T *>(inputs[0]->addr);
    S *data_size_addr = reinterpret_cast<S *>(inputs[1]->addr);
    T *new_weight_addr = reinterpret_cast<T *>(inputs[2]->addr);
    S *new_data_size_addr = reinterpret_cast<S *>(inputs[3]->addr);
    if (local_accum_cnt_ == 0) {
      ClearWeightAndDataSize();
    }

    MS_LOG(DEBUG) << "Iteration: " << KernelContext::GetInstance().curr_iter_num() << " launching FedAvgKernel for "
                  << name_ << " new data size is " << new_data_size_addr[0] << ", current total data size is "
                  << data_size_addr[0];
    for (size_t i = 0; i < inputs[2]->size / sizeof(T); i++) {
      weight_addr[i] += new_weight_addr[i];
    }
    data_size_addr[0] += new_data_size_addr[0];
    lock.unlock();

    local_accum_cnt_++;
    participated_ = true;
    Counter::GetInstance().ReportCount(
      name_, std::to_string(Counter::GetInstance().local_rank()) + "_" + std::to_string(local_accum_cnt_));
    return true;
  }
  void Reset() {
    local_accum_cnt_ = 0;
    done_ = false;
    participated_ = false;
    Counter::GetInstance().ResetCount(name_);
    KernelContext::GetInstance().put_value(kCtxFedAvgTotalDataSize, 0);
    return;
  }
  bool Done() { return done_; }
  void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    MS_EXCEPTION_IF_NULL(addr_storage);
    if (input_size_list_.size() != 4) {
      MS_LOG(EXCEPTION) << "FedAvgKernel needs 3 inputs, but input_size_list_ size is " << input_size_list_.size();
      return;
    }

    if (addr_storage->GetAllAddrs().count("weight") == 0) {
      weight_addr_ = addr_storage->GenWeightAddrPtr(kernel_node, cnode_weight_idx_);
      MS_EXCEPTION_IF_NULL(weight_addr_);
      addr_storage->AddAddr("weight", weight_addr_);
    }

    data_size_addr_ = addr_storage->GenNotWeightAddrPtr<S>(input_size_list_[1]);
    MS_EXCEPTION_IF_NULL(data_size_addr_);
    addr_storage->AddAddr("data_size", data_size_addr_);

    new_weight_addr_ = addr_storage->GenNotWeightAddrPtr<T>(input_size_list_[2]);
    MS_EXCEPTION_IF_NULL(new_weight_addr_);
    addr_storage->AddAddr("new_weight", new_weight_addr_);

    new_data_size_addr_ = addr_storage->GenNotWeightAddrPtr<S>(input_size_list_[3]);
    MS_EXCEPTION_IF_NULL(new_data_size_addr_);
    addr_storage->AddAddr("new_data_size", new_data_size_addr_);
    return;
  }

 private:
  void ClearWeightAndDataSize() {
    int ret = memset_s(weight_addr_->addr, weight_addr_->size, 0x00, weight_addr_->size);
    if (ret != 0) {
      MS_LOG(ERROR) << "memset_s error, errorno(" << ret << ")";
      return;
    }
    ret = memset_s(data_size_addr_->addr, data_size_addr_->size, 0x00, data_size_addr_->size);
    if (ret != 0) {
      MS_LOG(ERROR) << "memset_s error, errorno(" << ret << ")";
      return;
    }
    return;
  }
  size_t cnode_weight_idx_;
  AddressPtr weight_addr_;
  AddressPtr data_size_addr_;
  AddressPtr new_weight_addr_;
  AddressPtr new_data_size_addr_;
  bool participated_;
  std::mutex weight_mutex_;
};
}  // namespace ps
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_FED_AVG_KERNEL_H_
