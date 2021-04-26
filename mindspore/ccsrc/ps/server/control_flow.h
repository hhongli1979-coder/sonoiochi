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

#ifndef MINDSPORE_CCSRC_PS_SERVER_CONTROL_FLOW_H_
#define MINDSPORE_CCSRC_PS_SERVER_CONTROL_FLOW_H_

#include <memory>
#include <string>
#include <vector>
#include <utility>
#include "ps/common/common.h"
#include "ps/core/communicator/task_executor.h"
#include "ps/server/addr_storage.h"
#include "ps/server/kernel/aggr_kernel_factory.h"
#include "ps/server/kernel/optim_kernel_factory.h"

namespace mindspore {
namespace ps {
typedef struct {
  std::vector<AddressPtr> inputs;
  std::vector<AddressPtr> workspace;
  std::vector<AddressPtr> outputs;
} KernelParams;
class ControlFlow {
 public:
  ControlFlow()
      : server_mode_(ServerMode::kParameterServer),
        aggregation_done_(false),
        optimizing_done_(false),
        pull_model_done_(true),
        pull_cnt_per_step_(8),
        cur_pull_cnt_(0),
        addr_storage_(nullptr) {}
  ~ControlFlow() = default;
  // Initialize control flow with cnode. This cnode may be a forward kernel or a optimizer kernel.
  // worker_cnt is for aggregation kernel to judge whether aggregation is done.
  void Init(const CNodePtr &cnode, size_t worker_cnt);
  void UpdateData(const PushInputs &inputs);
  AddressPtr QueryData();
  AddressPtr GetWeight();
  void LaunchAggregator();
  void LaunchOptimizer();
  void ResetAggregatorStatus();
  void ResetOptimizerStatus();
  void ResetPullModelStatus();
  bool aggregation_done() const;
  bool optimizing_done() const;
  bool pull_model_done() const;

 private:
  ServerMode server_mode_;
  size_t push_cnt_per_step_;
  bool aggregation_done_;
  bool optimizing_done_;
  bool pull_model_done_;
  size_t pull_cnt_per_step_;
  size_t cur_pull_cnt_;
  // Each control flow stores addresses that it needs for aggregation and optimizing.
  std::shared_ptr<AddrStorage> addr_storage_;
  std::vector<std::pair<std::shared_ptr<AggregationKernel>, KernelParams>> aggregator_param_list_;
  std::vector<std::pair<std::shared_ptr<OptimizerKernel>, KernelParams>> optimizer_param_list_;

  void InitAggrKernel(const CNodePtr &cnode);
  void InitOptimKernel(const CNodePtr &cnode);
  bool GenerateOptimParamList(std::shared_ptr<OptimizerKernel> optim_kernel, std::shared_ptr<AddrStorage> addr_storage);
  bool GenerateAggrParamList(std::shared_ptr<AggregationKernel> aggr_kernel, std::shared_ptr<AddrStorage> addr_storage);
  std::vector<std::string> SelectAggrAlgo(const CNodePtr &cnode);
};  // namespace ps
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_TRAIN_CONTROL_FLOW_H_
