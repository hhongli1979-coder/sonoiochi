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

#ifndef MINDSPORE_CCSRC_PS_SERVER_TRAIN_ENGINE_H_
#define MINDSPORE_CCSRC_PS_SERVER_TRAIN_ENGINE_H_

#include <map>
#include <set>
#include <memory>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "ps/common/common.h"
#include "ps/core/communicator/task_executor.h"
#include "ps/server/control_flow.h"

namespace mindspore {
namespace ps {
class TrainEngine {
 public:
  static TrainEngine &GetInstance() {
    static TrainEngine instance;
    return instance;
  }
  // func_graph is the graph compiled by frontend. worker_cnt is the workers' number which will be used for aggregation.
  void Init(const FuncGraphPtr &func_graph, size_t worker_cnt);
  bool IsInited() const;
  void Train(const std::string &uri);
  void HandlePushMsg(const std::string &key, const PushInputs &inputs);
  void HandleUpdateModelMsg(const std::string &key, const PushInputs &inputs);
  void HandleAsyncUpdateModelMsg(const std::map<std::string, PushInputs> &feature_map);
  AddressPtr HandleBlockingPullMsg(const std::string &key);
  void HandleNonBlockingPullMsg(const std::string &key);
  AddressPtr HandleGetModelMsg(const std::string &key);
  std::map<std::string, AddressPtr> HandleAsyncGetModelMsg();
  bool IsAllWeightAggrDone();
  void ResetAllAggrStatus();
  std::map<std::string, AddressPtr> GetModel();
  bool Unmask();
  std::set<std::string> weight_keys() const;
  std::shared_ptr<core::TaskExecutor> task_executor() const;

 private:
  TrainEngine() : inited_(false), worker_cnt_(0), task_executor_(nullptr) {}
  ~TrainEngine() = default;
  TrainEngine(const TrainEngine &) = delete;
  TrainEngine &operator=(const TrainEngine &) = delete;

  std::string GetWeightFullName(const CNodePtr &cnode);
  // Server's graph is basically the same as Worker's graph, so we can get all information from func_graph for later
  // computations. Including forward and backward propagation, aggregation, optimizing, etc.
  void InitCtrlFlow(const FuncGraphPtr &func_graph);
  void Optimize(const std::string &key);

  bool inited_;
  size_t worker_cnt_;
  std::set<std::string> weight_keys_;
  std::shared_ptr<core::TaskExecutor> task_executor_;
  std::map<std::string, std::shared_ptr<ControlFlow>> ctrl_flows_;
  std::map<std::string, std::mutex> ctrl_flow_mutex_;
  std::map<std::string, std::condition_variable> ctrl_flow_cv_;
  // This mutex ensures that this model is threadsafe.
  std::mutex model_mutex_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_TRAIN_ENGINE_H_
