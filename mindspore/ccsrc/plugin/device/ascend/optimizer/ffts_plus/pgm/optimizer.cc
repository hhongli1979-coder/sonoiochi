/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/optimizer.h"

#include <map>
#include <utility>

namespace mindspore::opt::pgm {

// Utility function for modifying  and existing entry on a map or inserting a default value.
template <typename Map, typename Key, typename F, typename FDefault>
void InsertOrModify(Map *const map, const Key &key, const F &lambda, const FDefault &get_default) {
  MS_EXCEPTION_IF_NULL(map);
  if (map->count(key) == 0) {
    map->insert({key, get_default()});  // we insert the default when we don't find the element
  } else {
    lambda((*map)[key]);  // we apply the lambda function when we find the element
  }
}

const Pipeline &Optimizer::GetPipeline() const { return this->pipeline_; }

int32_t Optimizer::Iteration() { return this->iteration_; }

void Optimizer::Optimization() {
  const auto nodes = this->pog_.GetNodes();  // Copy of the nodes
  MS_LOG(DEBUG) << "Debut of the cutting.";
  auto cutting_output = (*this->pipeline_.cutting)(this->pog_);
  MS_LOG(DEBUG) << "End of the cutting... Debut of the mapper.";
  const auto schedule_input = (*this->pipeline_.cut2schedule)(cutting_output, this->pog_);
  MS_LOG(DEBUG) << "Mapping finish... Debut of the scheduling.";
  const auto schedule_output = (*this->pipeline_.scheduling)(schedule_input);
  MS_LOG(DEBUG) << "Scheduling finish... transforming the schedule to the dependencies.";
  const auto dependencies = ScheduleToDependencies(schedule_output);
  MS_LOG(DEBUG) << "Finished generating the dependencies... Begin the policy populate.";
  const auto number_of_threads = 1;  // TODO(samuelbt) stub

  // Map making correspond each node to its related dependencies.
  // Each node has threads, and each thread has dependencies.
  // The ThreadIdx is used to index the first vector.
  std::map<PreOptNodeId, std::vector<std::vector<std::pair<std::string, uint64_t>>>> deps_by_node;

  for (const auto &[from, to] : dependencies) {
    const auto from_thread = this->pog_.GetThread(from);
    const auto to_thread = this->pog_.GetThread(to);
    const auto node_id = from_thread.GetPonId();

    const auto dep_to_add = std::make_pair(to_thread.GetName(), to);
    InsertOrModify(
      &deps_by_node, node_id,
      [&](auto &vt) {
        // if the node is already in the map we add the dependency to the correct thread
        vt[from_thread.GetThreadIdx()].push_back(dep_to_add);
      },
      [&, number_of_threads, to_thread]() {
        // if the node is not present in the map. we initialise the bucket with empty vectors.
        std::vector<std::vector<std::pair<std::string, uint64_t>>> to_insert(
          number_of_threads, std::vector<std::pair<std::string, uint64_t>>{});
        to_insert[from_thread.GetThreadIdx()].push_back(dep_to_add);
        return to_insert;
      });
  }

  MS_LOG(DEBUG) << "Populating the policies";
  // Populate the policies
  this->policies_.clear();
  for (const auto &node : nodes) {  // TODO(samuelbt) review do we
    const auto &cut = cutting_output[node->GetId()];
    const auto &deps = deps_by_node[node->GetId()];

    // TODO(samuelbt) still not implemented core_num, fftsmode, scope_id, windows_size
    auto policy = Policy{{}, cut.cut_type, cut.cut_value, 2, 0, node->GetId(), node->GetName(), 1, deps};
    this->policies_.push_back(std::move(policy));
    MS_LOG(DEBUG) << "Policy populated for node id : " << node->GetId() << " name: " << node->GetName();
  }
  MS_LOG(DEBUG) << "Policies populated";
  ++this->iteration_;
}
const std::vector<Policy> &Optimizer::Policies() const { return this->policies_; }
}  // namespace mindspore::opt::pgm
