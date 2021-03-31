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

#include "ps/server/train_engine.h"
#include <set>
#include <memory>
#include <string>

namespace mindspore {
namespace ps {
void TrainEngine::Init(const FuncGraphPtr &func_graph, size_t worker_cnt) {
  MS_EXCEPTION_IF_NULL(func_graph);
  if (worker_cnt == 0) {
    MS_LOG(EXCEPTION) << "Server train worker count must be greater than 0";
    return;
  }
  worker_cnt_ = worker_cnt;

  // Create thread pool for train engine.
  thread_pool_ = std::make_shared<ThreadPool>(kTrainEngineThreadPoolSize, kTrainEngineMaxTaskNum);

  // Initialize each trainable parameter's control flow, including data storage, aggregation algorithms and optimizers.
  InitCtrlFlow(func_graph);
  // Get Server number.
  inited_ = true;
  return;
}

bool TrainEngine::IsInited() const { return inited_; }

void TrainEngine::Train(const std::string &uri) {
  MS_LOG(INFO) << "TrainEngine train " << uri;
  return;
}

void TrainEngine::HandlePushMsg(const std::string &key, const PushInputs &inputs) {
  MS_LOG(INFO) << "Handle push msg for parameter " << key;
  if (ctrl_flows_.count(key) == 0) {
    MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
    return;
  }
  std::mutex &mtx = ctrl_flow_mutex_[key];
  std::unique_lock<std::mutex> lock(mtx);
  while (!ctrl_flows_[key]->pull_model_done()) {
    lock.unlock();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    lock.lock();
  }
  ctrl_flows_[key]->UpdateData(inputs);
  ctrl_flows_[key]->LaunchAggregator();
  if (ctrl_flows_[key]->aggregation_done()) {
    Optimize(key);
    ctrl_flows_[key]->ResetPullModelStatus();
    ctrl_flows_[key]->ResetAggregatorStatus();
  }
  lock.unlock();
  return;
}

void TrainEngine::HandleUpdateModelMsg(const std::string &key, const PushInputs &inputs) {
  MS_LOG(INFO) << "Handle updateModel msg for parameter " << key;
  if (ctrl_flows_.count(key) == 0) {
    MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
    return;
  }
  std::mutex &mtx = ctrl_flow_mutex_[key];
  std::unique_lock<std::mutex> lock(mtx);
  ctrl_flows_[key]->UpdateData(inputs);
  ctrl_flows_[key]->LaunchAggregator();
  lock.unlock();
  return;
}

void TrainEngine::HandleAsyncUpdateModelMsg(const std::map<std::string, PushInputs> &inputs) {
  std::unique_lock<std::mutex> lock(model_mutex_);
  for (auto &weight : inputs) {
    const std::string &key = weight.first;
    if (ctrl_flows_.count(key) == 0) {
      MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
      continue;
    }

    const PushInputs &inputs = weight.second;
    ctrl_flows_[key]->UpdateData(inputs);
    ctrl_flows_[key]->LaunchAggregator();
  }
  return;
}

AddressPtr TrainEngine::HandleBlockingPullMsg(const std::string &key) {
  MS_LOG(INFO) << "Handle blocking pull msg for parameter " << key;
  if (ctrl_flows_.count(key) == 0) {
    MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
    return nullptr;
  }
  std::mutex &mtx = ctrl_flow_mutex_[key];
  std::unique_lock<std::mutex> lock(mtx);
  while (!ctrl_flows_[key]->optimizing_done()) {
    lock.unlock();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    lock.lock();
  }
  auto addr = ctrl_flows_[key]->QueryData();
  if (ctrl_flows_[key]->pull_model_done()) {
    ctrl_flows_[key]->ResetOptimizerStatus();
  }
  lock.unlock();
  return addr;
}

void TrainEngine::HandleNonBlockingPullMsg(const std::string &key) {
  MS_LOG(INFO) << "Handle none blocking pull msg for parameter " << key;
  if (ctrl_flows_.count(key) == 0) {
    MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
    return;
  }
  std::mutex &mtx = ctrl_flow_mutex_[key];
  std::unique_lock<std::mutex> lock(mtx);
  if (!ctrl_flows_[key]->optimizing_done()) {
    return;
  } else {
    ctrl_flows_[key]->QueryData();
  }
  lock.unlock();
  return;
}

AddressPtr TrainEngine::HandleGetModelMsg(const std::string &key) {
  MS_LOG(INFO) << "Handle getModel msg for parameter " << key;
  if (ctrl_flows_.count(key) == 0) {
    MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
    return nullptr;
  }
  std::mutex &mtx = ctrl_flow_mutex_[key];
  std::unique_lock<std::mutex> lock(mtx);
  auto addr = ctrl_flows_[key]->QueryData();
  lock.unlock();
  return addr;
}

std::map<std::string, AddressPtr> TrainEngine::HandleAsyncGetModelMsg() {
  std::unique_lock<std::mutex> lock(model_mutex_);
  return GetModel();
}

bool TrainEngine::IsAllWeightAggrDone() {
  for (auto key : weight_keys_) {
    std::mutex &mtx = ctrl_flow_mutex_[key];
    std::unique_lock<std::mutex> lock(mtx);
    if (!ctrl_flows_[key]->aggregation_done()) {
      MS_LOG(DEBUG) << "Update model for " << key << " is not done yet.";
      return false;
    }
    lock.unlock();
  }
  return true;
}

void TrainEngine::ResetAllAggrStatus() {
  for (auto key : weight_keys_) {
    std::mutex &mtx = ctrl_flow_mutex_[key];
    std::unique_lock<std::mutex> lock(mtx);
    ctrl_flows_[key]->ResetAggregatorStatus();
    lock.unlock();
  }
  return;
}

std::map<std::string, AddressPtr> TrainEngine::GetModel() {
  std::map<std::string, AddressPtr> model;
  std::set<std::string> full_names = weight_keys();
  for (auto weight_full_name : full_names) {
    std::mutex &mtx = ctrl_flow_mutex_[weight_full_name];
    std::unique_lock<std::mutex> lock(mtx);
    auto addr = ctrl_flows_[weight_full_name]->GetWeight();
    lock.unlock();
    if (addr == nullptr) {
      MS_LOG(WARNING) << "Get weight of " << weight_full_name << " failed.";
      continue;
    }
    model[weight_full_name] = addr;
  }
  return model;
}

bool TrainEngine::Unmask() {
  auto model = GetModel();
  if (model.empty()) {
    MS_LOG(ERROR) << "Unmasking failed because the model is empty.";
    return false;
  }
  return true;
  // return CipherMgr::GetInstance().Unmask(model);
}

std::set<std::string> TrainEngine::weight_keys() const { return weight_keys_; }

std::shared_ptr<ThreadPool> TrainEngine::thread_pool() const { return thread_pool_; }

std::string TrainEngine::GetWeightFullName(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  std::string cnode_name = AnfAlgo::GetCNodeName(cnode);
  if (kNameToIdxMap.count(cnode_name) == 0) {
    return "";
  }
  const NameToIndex &index_info = kNameToIdxMap.at(cnode_name);
  size_t weight_idx = index_info.at("inputs").at("weight");
  AnfNodePtr weight_node = AnfAlgo::VisitKernelWithReturnType(AnfAlgo::GetInputNode(cnode, weight_idx), 0).first;
  MS_EXCEPTION_IF_NULL(weight_node);
  if (!weight_node->isa<Parameter>()) {
    MS_LOG(EXCEPTION) << weight_idx << " input of " << cnode_name << " is not a Parameter.";
  }
  return weight_node->fullname_with_scope();
}

void TrainEngine::InitCtrlFlow(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto cnodes = func_graph->GetOrderedCnodes();
  for (auto cnode : cnodes) {
    MS_EXCEPTION_IF_NULL(cnode);
    std::string weight_full_name = GetWeightFullName(cnode);
    if (weight_full_name.empty()) {
      continue;
    }
    if (ctrl_flows_.count(weight_full_name) != 0) {
      MS_LOG(WARNING) << weight_full_name << " already has its control flow.";
      return;
    }
    std::shared_ptr<ControlFlow> ctrl_flow = std::make_shared<ControlFlow>();
    // One control flow is mapped to one weight full name because server always receives weight full name as key.
    // To get weight full name, cnode may be a forward kernel or optimizer kernel.
    ctrl_flows_[weight_full_name] = ctrl_flow;
    ctrl_flow_mutex_[weight_full_name];
    ctrl_flow_cv_[weight_full_name];
    ctrl_flow->Init(cnode, worker_cnt_);
    weight_keys_.insert(weight_full_name);
    MS_LOG(DEBUG) << "Initializing control flow for key " << weight_full_name << " success.";
  }
}

void TrainEngine::Optimize(const std::string &key) {
  MS_LOG(INFO) << "Optimize for parameter " << key;
  if (ctrl_flows_.count(key) == 0) {
    MS_LOG(WARNING) << "Parameter " << key << " is not registered in server.";
    return;
  }
  // std::mutex &mtx = ctrl_flow_mutex_[key];
  // std::condition_variable &cv = ctrl_flow_cv_[key];
  // std::unique_lock<std::mutex> lock(mtx);
  ctrl_flows_[key]->LaunchOptimizer();
  // lock.unlock();
  // cv.notify_all();
}
}  // namespace ps
}  // namespace mindspore
