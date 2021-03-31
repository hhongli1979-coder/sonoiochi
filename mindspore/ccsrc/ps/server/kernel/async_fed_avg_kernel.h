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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_ASYNC_FED_AVG_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_ASYNC_FED_AVG_KERNEL_H_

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

namespace mindspore {
namespace ps {
// AsyncFedAvgKernel is only used for demonstration for now. It doesn't support AllReduce across multiple servers, that
// is to say, AsyncFedAvgKernel only updates weights in local process.

// AsyncFedAvgKernel implements the algorithm described in the paper <https://arxiv.org/abs/1903.03934> of Asynchronous
// Federated Optimization:
// α{t} = α * pow(t - τ + 1, -a).
// X{t} = (1 - α{t}) * X{t - 1} + α{t} * X{new}.
// X: The weight of a certain iteration.
// α: Hyperparameter, which can be set by user from context. Default 1.0.
// t: Server iteration number.
// τ: Client iteration number.
// a: Hyperparameter, default 0.5.
template <typename T, typename S>
class AsyncFedAvgKernel : public AggregationKernel {
 public:
  AsyncFedAvgKernel() {}
  ~AsyncFedAvgKernel() override = default;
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
    input_size_list_.push_back(sizeof(size_t));
    input_size_list_.push_back(sizeof(size_t));
    alpha_ = PSContext::instance()->async_fed_avg_alpha();
    return;
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    std::unique_lock<std::mutex> lock(weight_mutex_);
    T *weight_addr = reinterpret_cast<T *>(inputs[0]->addr);
    S *data_size_addr = reinterpret_cast<S *>(inputs[1]->addr);
    T *new_weight_addr = reinterpret_cast<T *>(inputs[2]->addr);
    S *new_data_size_addr = reinterpret_cast<S *>(inputs[3]->addr);
    S *server_iteration_addr_ = reinterpret_cast<S *>(inputs[4]->addr);
    S *client_iteration_addr_ = reinterpret_cast<S *>(inputs[5]->addr);

    data_size_addr[0] += new_data_size_addr[0];
    // for (size_t i = 0; i < inputs[2]->size / sizeof(T); i++) {
    //   weight_addr[i] += (new_weight_addr[i] * new_data_size_addr[0]) / data_size_addr[0];
    // }
    S server_iteration = server_iteration_addr_[0];
    S client_iteration = client_iteration_addr_[0];
    if (server_iteration < client_iteration) {
      MS_LOG(ERROR) << "Server iteration or client iteration is invalid.";
      return false;
    }
    auto alpha_for_new = alpha_ * pow(server_iteration - client_iteration + 1, -a_);
    auto alpha_for_old = 1 - alpha_for_new;
    for (size_t i = 0; i < inputs[2]->size / sizeof(T); i++) {
      weight_addr[i] = alpha_for_old * weight_addr[i] + alpha_for_new * new_weight_addr[i];
    }
    return true;
  }
  void Reset() { return; }
  bool Done() { return done_; }
  void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    MS_EXCEPTION_IF_NULL(addr_storage);
    if (input_size_list_.size() != 6) {
      MS_LOG(EXCEPTION) << "AsyncFedAvgKernel needs 6 inputs, but input_size_list_ size is " << input_size_list_.size();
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

    server_iteration_addr_ = addr_storage->GenNotWeightAddrPtr<S>(input_size_list_[4]);
    MS_EXCEPTION_IF_NULL(server_iteration_addr_);
    addr_storage->AddAddr("server_iteration", server_iteration_addr_);

    client_iteration_addr_ = addr_storage->GenNotWeightAddrPtr<S>(input_size_list_[5]);
    MS_EXCEPTION_IF_NULL(client_iteration_addr_);
    addr_storage->AddAddr("client_iteration", client_iteration_addr_);
    return;
  }

 private:
  float alpha_;
  float a_;
  size_t cnode_weight_idx_;
  AddressPtr weight_addr_;
  AddressPtr data_size_addr_;
  AddressPtr new_weight_addr_;
  AddressPtr new_data_size_addr_;
  AddressPtr server_iteration_addr_;
  AddressPtr client_iteration_addr_;
  std::mutex weight_mutex_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_ASYNC_FED_AVG_KERNEL_H_
