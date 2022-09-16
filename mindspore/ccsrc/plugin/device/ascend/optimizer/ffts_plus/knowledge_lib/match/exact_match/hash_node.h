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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_HASH_NODE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_HASH_NODE_H_
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <nlohmann/json.hpp>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/type_id.h"

namespace mindspore {
namespace opt {
class HashNode {
 public:
  HashNode() : id_(0) {}
  ~HashNode() = default;

  void Init(const CNodePtr &node);
  void SetNodeId(uint32_t id);
  size_t Hash(bool use_id = true) const;

 private:
  void ExtractFeatures(const CNodePtr &node);
  std::string SerializeFeatures(bool use_id = true) const;

  // node scope name
  std::string name_;
  // id to prevent hash confliction
  uint32_t id_;
  // operator type
  std::string op_type_;
  // device side infos including dtypes, shapes, formats
  std::vector<TypeId> input_dtypes_;
  std::vector<std::vector<int64_t>> input_shapes_;
  std::vector<std::string> input_formats_;
  std::vector<TypeId> output_dtypes_;
  std::vector<std::vector<int64_t>> output_shapes_;
  std::vector<std::string> output_formats_;
};

using HashNodePtr = std::shared_ptr<HashNode>;
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_HASH_NODE_H_
