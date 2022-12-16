//
// Created by z50021472 on 2022/4/26.
//

#ifndef MINDSPORE_RECOMPUTE_NODE_H
#define MINDSPORE_RECOMPUTE_NODE_H

#include <string>
#include <utility>
#include <vector>
#include <set>
#include <memory>

#include "recompute_tensor.h"
#include "recompute_param.h"

namespace mindspore {
namespace auto_recompute {
enum NodeType { kCommonNode, kCommunicationNode };

class ARNode {
 public:
  CNodePtr origin_cnode_;
  std::string scope_full_name_;

  std::set<size_t> input_node_id_;
  std::map<size_t, size_t> input_node_id_with_tensor_size_;  // {id, size}
  std::set<size_t> output_node_id_;
  std::map<size_t, size_t> output_node_id_with_tensor_size_;
  std::set<ARTensorPtr> tensors_;

  std::vector<ARTensorPtr> input_tensors_;
  std::vector<ARTensorPtr> output_tensors_;
  std::vector<ARTensorPtr> workspace_tensors_;
  std::map<size_t, ARParamPtr> input_parameters_map_;

  bool cannot_recompute = false;
  bool recompute = false;
  double runtime_cost = 0.0;
  bool IsBPNode = false;
  bool not_selected = true;
  size_t output_memory_ = 0;
  size_t workspace_memory_ = 0;
  size_t output_for_grad_memory_ = 0;

  ARNode(CNodePtr origin_cnode, std::string scope_full_name, size_t id, NodeType type)
      : origin_cnode_(std::move(origin_cnode)), scope_full_name_(std::move(scope_full_name)), id_(id), type_(type) {}
  ARNode(const ARNode &) = delete;
  ARNode &operator=(const ARNode &) = delete;
  ~ARNode() = default;

  size_t GetID() const { return id_; }
  NodeType GetType() const { return type_; }

  void UpdateMemory() {
    for (const auto &tensor : output_tensors_) output_memory_ += tensor->aligned_size_;
    for (const auto &tensor : output_tensors_)
      if (tensor->type_ == kTensorToGrad) output_for_grad_memory_ += tensor->aligned_size_;
    for (const auto &tensor : workspace_tensors_) workspace_memory_ += tensor->aligned_size_;
  }

 private:
  const size_t id_{0};  // original_cnode order id
  const NodeType type_;
};

using ARNodePtr = std::shared_ptr<ARNode>;
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_RECOMPUTE_NODE_H
