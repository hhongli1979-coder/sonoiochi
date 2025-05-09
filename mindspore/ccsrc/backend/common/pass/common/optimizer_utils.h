/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_OPTIMIZER_UTILS_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_OPTIMIZER_UTILS_H_

#include <vector>
#include "ir/func_graph.h"
#include "include/backend/visible.h"
#if (defined(ENABLE_CPU) && !defined(_WIN32) && !defined(__APPLE__))
#include "mindspore/ccsrc/include/backend/distributed/collective/collective_manager.h"
#endif
#include "mindspore/ccsrc/frontend/parallel/device_manager.h"

namespace mindspore {
namespace opt {
using RankList = std::vector<uint32_t>;

class BACKEND_COMMON_EXPORT OptimizerUtils {
 public:
  static void MoveContrlDepend(const FuncGraphPtr &func_graph, const AnfNodePtr &from_node, const AnfNodePtr &to_node);
  static std::vector<CNodePtr> MoveDataDepend(const FuncGraphPtr &func_graph, const AnfNodePtr &from_node,
                                              const CNodePtr &to_node);
  static void ReplaceDataDepend(const FuncGraphPtr &func_graph, const std::vector<CNodePtr> &old_nodes,
                                const AnfNodePtr &new_node);

  static inline std::string HashName(const std::string &origin_name) {
    return std::to_string(std::hash<string>{}(origin_name));
  }

  static inline std::string RankListName(const RankList &ranks) {
    std::string rank_list_name;
    for (auto it = ranks.begin(); it != ranks.end(); ++it) {
      if (it == ranks.begin()) {
        rank_list_name = std::to_string(*it);
      } else {
        rank_list_name += "-" + std::to_string(*it);
      }
    }
    return rank_list_name;
  }

  // Group name is generated using the increasing ranks of the devices.
  // E.g. the devices' ranks are '<0, 5, 3, 7, 1>', and the generated group name
  // is '0-1-3-5-7'.
  static inline std::string GenerateGroupNameByRanks(RankList ranks) {
    std::sort(ranks.begin(), ranks.end());  // sorted in increasing order
    std::string rank_list_name = RankListName(ranks);

    // hash rank-list-name and add ranks' size as prefix
    std::string group_hash_name = HashName(rank_list_name);
    std::string group_name = std::to_string(ranks.size()) + "-" + group_hash_name;
    return group_name;
  }

  // Create the group with only the given devices' ranks.
  static inline bool CreateGroup(const RankList &dev_ranks, std::string *group_name) {
    mindspore::HashSet<uint32_t> rank_set(dev_ranks.begin(), dev_ranks.end());
    if (dev_ranks.size() != rank_set.size()) {
      MS_LOG(ERROR) << "Invalid dev ranks(" << dev_ranks << "), it has the Duplicate elements in list";
      return false;
    }
    *group_name = GenerateGroupNameByRanks(dev_ranks);
#if (defined(ENABLE_CPU) && !defined(_WIN32) && !defined(__APPLE__))
    const auto &collective_manager = mindspore::distributed::collective::CollectiveManager::instance();
    if (collective_manager->initialized()) {
      auto group_map = collective_manager->get_group_map();
      if (group_map.find(*group_name) != group_map.end()) {
        MS_LOG(WARNING) << "The group " << *group_name << " has already existed.";
        return true;
      }
      if (collective_manager->CreateCommunicationGroup(*group_name, dev_ranks)) {
        return true;
      }
    }
#endif
    return false;
  }
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_OPTIMIZER_UTILS_H_
