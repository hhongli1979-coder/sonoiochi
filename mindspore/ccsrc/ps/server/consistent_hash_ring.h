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

#ifndef MINDSPORE_CCSRC_PS_SERVER_CONSISTENT_HASH_RING_H_
#define MINDSPORE_CCSRC_PS_SERVER_CONSISTENT_HASH_RING_H_

#include <map>
#include <string>
#include "utils/log_adapter.h"

namespace mindspore {
namespace ps {
class ConsistentHashRing {
 public:
  explicit ConsistentHashRing(uint32_t virtual_node_num = 128) : virtual_node_num_(virtual_node_num) {}
  ~ConsistentHashRing() = default;

  bool Insert(uint32_t rank) {
    std::string physical_node_hash_key = std::to_string(rank);
    for (uint32_t i = 0; i < virtual_node_num_; i++) {
      physical_node_hash_key += "#" + std::to_string(i);
      MS_LOG(DEBUG) << "Insert virtual node " << physical_node_hash_key << " for node " << rank;

      size_t hash_value = std::hash<std::string>()(physical_node_hash_key);
      if (ring_.count(hash_value) != 0) {
        MS_LOG(WARNING) << "Virtual node " << physical_node_hash_key << " is already mapped to the ring.";
        continue;
      }

      ring_[hash_value] = rank;
    }
    return true;
  }

  bool Erase(uint32_t rank) {
    for (auto iterator = ring_.begin(); iterator != ring_.end();) {
      if (iterator->second == rank) {
        ring_.erase(iterator++);
      }
    }
    return true;
  }

  uint32_t Find(const std::string &key) {
    size_t hash_value = std::hash<std::string>()(key);
    auto iterator = ring_.lower_bound(hash_value);
    if (iterator == ring_.end()) {
      // If the virtual node is not found clockwise, the key will be mapped to the first virtual node on the ring.
      iterator = ring_.begin();
    }
    return iterator->second;
  }

  void Print() {
    MS_LOG(INFO) << "Print consistent hash ring for servers.";
    for (auto &vnode : ring_) {
      MS_LOG(INFO) << "Virtual node hash value: " << vnode.first << ", physical node: " << vnode.second;
    }
    size_t total_load = 0;
    size_t last_node_position = 0;
    for (auto iter = ring_.begin(); iter != ring_.end(); iter++) {
      size_t load = iter->first - last_node_position;
      last_node_position = iter->first;
      total_load += load;
      MS_LOG(INFO) << "Virtual node hash value: " << iter->first << ", physical node: " << iter->second
                   << ", load of this node is " << load;
    }
    MS_LOG(INFO) << "Ring total load is " << total_load << ", UINT64_MAX is " << UINT64_MAX;
    return;
  }

 private:
  uint32_t virtual_node_num_;
  // The hash ring for the server nodes. Key is the hash value of the virtual node. Value is the physical node' rank id.
  std::map<size_t, uint32_t> ring_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_CONSISTENT_HASH_RING_H_
