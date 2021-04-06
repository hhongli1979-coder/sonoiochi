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

#include "ps/server/control_flow.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <algorithm>
#include "ps/ps_context.h"

namespace mindspore {
namespace ps {
void ControlFlow::Init(const CNodePtr &cnode, size_t worker_cnt) {
  MS_EXCEPTION_IF_NULL(cnode);
  push_cnt_per_step_ = worker_cnt;
  pull_cnt_per_step_ = worker_cnt;
  addr_storage_ = std::make_shared<AddrStorage>();
  MS_EXCEPTION_IF_NULL(addr_storage_);

  MS_LOG(DEBUG) << "Start initializing aggregation kernels for " << AnfAlgo::GetCNodeName(cnode);
  InitAggrKernel(cnode);
  MS_LOG(DEBUG) << "Initializing aggregation kernels for " << AnfAlgo::GetCNodeName(cnode) << " success.";

  MS_LOG(DEBUG) << "Start initializing optimizer kernel for " << AnfAlgo::GetCNodeName(cnode);
  InitOptimKernel(cnode);
  MS_LOG(DEBUG) << "Initializing optimizer kernel for " << AnfAlgo::GetCNodeName(cnode) << " success.";
}

void ControlFlow::UpdateData(const PushInputs &inputs) {
  std::map<std::string, AddressPtr> name_to_addr = addr_storage_->GetAllAddrs();
  for (auto input : inputs) {
    std::string name = input.first;
    if (name_to_addr.count(name) == 0) {
      continue;
    }

    MS_LOG(DEBUG) << "Update data for " << name << ". Destination size: " << name_to_addr[name]->size
                  << ". Source size: " << input.second.input_size;
    int ret =
      memcpy_s(name_to_addr[name]->addr, name_to_addr[name]->size, input.second.input_addr, input.second.input_size);
    if (ret != 0) {
      MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
      return;
    }
  }
  return;
}

AddressPtr ControlFlow::QueryData() {
  cur_pull_cnt_++;
  if (cur_pull_cnt_ == pull_cnt_per_step_) {
    pull_model_done_ = true;
  }
  std::map<std::string, AddressPtr> name_to_addr = addr_storage_->GetAllAddrs();
  return name_to_addr["weight"];
}

AddressPtr ControlFlow::GetWeight() {
  std::map<std::string, AddressPtr> name_to_addr = addr_storage_->GetAllAddrs();
  return name_to_addr["weight"];
}

void ControlFlow::LaunchAggregator() {
  bool all_aggregation_done = true;
  for (auto aggregator : aggregator_param_list_) {
    auto aggr_kernel = aggregator.first;
    RETURN_VOID_IF_NULL(aggr_kernel);
    auto params = aggregator.second;
    bool ret = aggr_kernel->Launch(params.inputs, params.workspace, params.outputs);
    if (!ret) {
      MS_LOG(ERROR) << "Launch aggregation kernel " << typeid(aggr_kernel.get()).name() << " failed.";
      continue;
    }
    // Judge whether aggregation is done for all workers.
    if (!aggr_kernel->Done()) {
      all_aggregation_done = false;
    }
  }
  if (all_aggregation_done) {
    aggregation_done_ = true;
  }
  return;
}

void ControlFlow::LaunchOptimizer() {
  for (auto optimizer : optimizer_param_list_) {
    auto optim_kernel = optimizer.first;
    RETURN_VOID_IF_NULL(optim_kernel);
    auto params = optimizer.second;
    bool ret = optim_kernel->Launch(params.inputs, params.workspace, params.outputs);
    if (!ret) {
      MS_LOG(ERROR) << "Launch optimizer kernel " << typeid(optim_kernel.get()).name() << " failed.";
      continue;
    }
  }
  optimizing_done_ = true;
  return;
}

void ControlFlow::ResetAggregatorStatus() {
  aggregation_done_ = false;
  for (auto aggregation_info : aggregator_param_list_) {
    aggregation_info.first->Reset();
  }
}

void ControlFlow::ResetOptimizerStatus() { optimizing_done_ = false; }

void ControlFlow::ResetPullModelStatus() {
  cur_pull_cnt_ = 0;
  pull_model_done_ = false;
}

bool ControlFlow::aggregation_done() const {
  for (auto aggregation_info : aggregator_param_list_) {
    if (!aggregation_info.first->Done()) {
      return false;
    }
  }
  return true;
}

bool ControlFlow::optimizing_done() const { return optimizing_done_; }

bool ControlFlow::pull_model_done() const { return pull_model_done_; }

void ControlFlow::InitAggrKernel(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  std::vector<std::string> aggr_kernel_names = SelectAggrAlgo(cnode);
  for (auto name : aggr_kernel_names) {
    auto aggr_kernel = AggrKernelFactory::GetInstance().Create(name, cnode);
    if (aggr_kernel == nullptr) {
      MS_LOG(EXCEPTION) << "Failed to aggregation kernel " << name << " for " << AnfAlgo::GetCNodeName(cnode);
      return;
    }
    aggr_kernel->set_done_cnt(push_cnt_per_step_);
    aggr_kernel->InitKernel(cnode);
    aggr_kernel->AllocMem(cnode, addr_storage_);
    if (!GenerateAggrParamList(aggr_kernel, addr_storage_)) {
      MS_LOG(ERROR) << "Generating aggregation kernel parameter list failed.";
      return;
    }
  }
  return;
}

void ControlFlow::InitOptimKernel(const CNodePtr &cnode) {
  if (PSContext::instance()->server_mode() == kServerModeFL) {
    MS_LOG(DEBUG) << "Federated learning mode doesn't need optimizer kernel.";
    return;
  }
  MS_EXCEPTION_IF_NULL(cnode);
  auto optim_kernel = OptimKernelFactory::GetInstance().Create(AnfAlgo::GetCNodeName(cnode), cnode);
  if (optim_kernel == nullptr) {
    MS_LOG(EXCEPTION) << "Failed to optimizer kernel for " << AnfAlgo::GetCNodeName(cnode);
    return;
  }
  optim_kernel->InitKernel(cnode);
  optim_kernel->AllocMem(cnode, addr_storage_);
  if (!GenerateOptimParamList(optim_kernel, addr_storage_)) {
    MS_LOG(ERROR) << "Generating optimizer kernel parameter list failed.";
    return;
  }
  return;
}

bool ControlFlow::GenerateOptimParamList(std::shared_ptr<OptimizerKernel> optim_kernel,
                                         std::shared_ptr<AddrStorage> addr_storage) {
  RETURN_IF_NULL(optim_kernel, false);
  RETURN_IF_NULL(addr_storage, false);
  KernelParams optim_params;
  auto input_names = optim_kernel->input_names();
  std::transform(input_names.begin(), input_names.end(), std::back_inserter(optim_params.inputs),
                 [&](const std::string &name) { return addr_storage->GetAllAddrs()[name]; });
  auto workspace_names = optim_kernel->workspace_names();
  std::transform(workspace_names.begin(), workspace_names.end(), std::back_inserter(optim_params.workspace),
                 [&](const std::string &name) { return addr_storage->GetAllAddrs()[name]; });
  auto output_names = optim_kernel->output_names();
  std::transform(output_names.begin(), output_names.end(), std::back_inserter(optim_params.outputs),
                 [&](const std::string &name) { return addr_storage->GetAllAddrs()[name]; });
  optimizer_param_list_.push_back(std::make_pair(optim_kernel, optim_params));
  return true;
}

bool ControlFlow::GenerateAggrParamList(std::shared_ptr<AggregationKernel> aggr_kernel,
                                        std::shared_ptr<AddrStorage> addr_storage) {
  RETURN_IF_NULL(aggr_kernel, false);
  RETURN_IF_NULL(addr_storage, false);
  KernelParams aggr_params;
  auto input_names = aggr_kernel->input_names();
  std::transform(input_names.begin(), input_names.end(), std::back_inserter(aggr_params.inputs),
                 [&](const std::string &name) { return addr_storage->GetAllAddrs()[name]; });
  auto workspace_names = aggr_kernel->workspace_names();
  std::transform(workspace_names.begin(), workspace_names.end(), std::back_inserter(aggr_params.workspace),
                 [&](const std::string &name) { return addr_storage->GetAllAddrs()[name]; });
  auto output_names = aggr_kernel->output_names();
  std::transform(output_names.begin(), output_names.end(), std::back_inserter(aggr_params.outputs),
                 [&](const std::string &name) { return addr_storage->GetAllAddrs()[name]; });
  aggregator_param_list_.push_back(std::make_pair(aggr_kernel, aggr_params));
  return true;
}

std::vector<std::string> ControlFlow::SelectAggrAlgo(const CNodePtr &cnode) {
  std::vector<std::string> aggr_algorithm = {};
  if (PSContext::instance()->server_mode() == kServerModeFL) {
    if (PSContext::instance()->use_async_fed_avg()) {
      aggr_algorithm.push_back("AsyncFedAvg");
    } else {
      aggr_algorithm.push_back("FedAvg");
    }
  } else if (PSContext::instance()->server_mode() == kServerModePS) {
    aggr_algorithm.push_back("DenseGradAccum");
  } else {
    MS_LOG(ERROR) << "Server doesn't support mode " << PSContext::instance()->server_mode();
  }

  MS_LOG(INFO) << "Aggregation algorithm selection result: " << aggr_algorithm;
  return aggr_algorithm;
}
}  // namespace ps
}  // namespace mindspore
