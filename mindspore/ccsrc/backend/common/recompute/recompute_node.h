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

#ifndef MINDSPORE_RECOMPUTE_NODE_H
#define MINDSPORE_RECOMPUTE_NODE_H

#include <string>
#include <utility>
#include <vector>
#include <set>
#include <memory>
#include "recompute_tensor.h"

namespace mindspore {
namespace auto_recompute {

class ARNode {
 public:
  CNodePtr origin_cnode_;

  std::set<size_t> input_node_id_;
  std::map<size_t, size_t> input_node_id_with_tensor_size_;
  std::set<size_t> output_node_id_;
  std::map<size_t, size_t> output_node_id_with_tensor_size_;

  std::vector<ARTensorPtr> input_tensors_;
  std::vector<ARTensorPtr> output_tensors_;
  bool recompute = false;
  bool cannot_recompute_ = false;
  bool bp_node_ = false;
  bool has_bp_output_ = false;
  size_t input_memory_ = 0;
  size_t output_memory_ = 0;
  size_t output_for_grad_memory_ = 0;

  ARNode(CNodePtr origin_cnode, size_t id) : origin_cnode_(std::move(origin_cnode)), id_(id) {}
  ARNode(const ARNode &) = delete;
  ARNode &operator=(const ARNode &) = delete;
  ~ARNode() = default;

  size_t GetID() const { return id_; }

  void UpdateMemory() {
    for (const auto &tensor : input_tensors_) input_memory_ += tensor->aligned_size_;
    for (const auto &tensor : output_tensors_) output_memory_ += tensor->aligned_size_;
    for (const auto &tensor : output_tensors_)
      if (tensor->to_grad_) output_for_grad_memory_ += tensor->aligned_size_;
  }

 private:
  const size_t id_{0};  // original_cnode order id
};

using ARNodePtr = std::shared_ptr<ARNode>;
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_RECOMPUTE_NODE_H
