/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_NODE_H
#define MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_NODE_H

#include <string>
#include <utility>
#include <vector>
#include <set>
#include <memory>
#include "backend/common/recompute/recompute_tensor.h"
#include "backend/common/somas/somas_tensor.h"
#include "backend/common/somas/somas_node.h"

using SomasTensorPtr = std::shared_ptr<mindspore::somas::SomasTensor>;
using SomasNodePtr = std::shared_ptr<mindspore::somas::SomasNode>;
namespace mindspore {
namespace auto_recompute {

class ARNode {
 public:
  CNodePtr origin_cnode_;
  std::string scope_full_name_;

  std::set<size_t> input_node_id_;
  std::map<size_t, size_t> input_node_id_with_tensor_size_;
  std::set<size_t> output_node_id_;
  std::map<size_t, size_t> output_node_id_with_tensor_size_;

  std::vector<ARTensorPtr> input_tensors_;
  std::vector<ARTensorPtr> output_tensors_;
  bool recompute = false;
  bool cannot_recompute = false;
  bool is_bp_node = false;

  ARNode(CNodePtr origin_cnode, size_t id) : origin_cnode_(std::move(origin_cnode)), id_(id) {}
  ARNode(SomasNodePtr somas_node, std::vector<ARTensorPtr> &tensor_list) {
    scope_full_name_ = std::move(somas_node->scope_full_name_);
    id_ = somas_node->GetId();
    for (auto &somas_tensor : somas_node->input_tensors_) {
      auto &tensor = tensor_list[somas_tensor->GetId()];
      input_tensors_.push_back(tensor);
    }
    for (auto &somas_tensor : somas_node->output_tensors_) {
      auto &tensor = tensor_list[somas_tensor->GetId()];
      output_tensors_.push_back(tensor);
    }
  }
  ARNode(const ARNode &) = delete;
  ARNode &operator=(const ARNode &) = delete;
  ~ARNode() = default;

  size_t GetID() const { return id_; }

 private:
  size_t id_{0};  // original_cnode order id
};

using ARNodePtr = std::shared_ptr<ARNode>;
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_NODE_H
