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

#ifndef MINDSPORE_CORE_IR_EXEC_NODE_H
#define MINDSPORE_CORE_IR_EXEC_NODE_H

#include "ir/value.h"
#include <utility>
#include <vector>
#include <string>

namespace mindspore {
using PrimitivePtr = std::shared_ptr<Primitive>;
class SNode;
using SNodePtr = std::shared_ptr<SNode>;
using SNodePtrList = std::vector<SNodePtr>;
class VNode;
using VNodePtr = std::shared_ptr<VNode>;
class PNode;
using PNodePtr = std::shared_ptr<PNode>;
using PNodeWeakPtr = std::weak_ptr<PNode>;
class MS_CORE_API SNode : public AnfNode {
 public:
  /// \brief Constructor.
  ///
  /// \param[in] prim The primitive for SNode.
  /// \param[in] inputs The input edge for SNode.
  /// \param[in] func_graph The FuncGraph to which this AnfNode belongs.
  SNode(PrimitivePtr prim, std::vector<AnfNodePtr> &&inputs, const FuncGraphPtr &func_graph)
      : AnfNode(func_graph), primitive_(std::move(prim)), inputs_(std::move(inputs)) {}
  /// \brief Destructor.
  ~SNode() override = default;
  /// \brief Set device target.
  /// \param[in] device target of SNode.
  PrimitivePtr primitive() { return primitive_; }
  /// \brief Set device target.
  /// \param[in] device target of SNode.
  void set_device_target(const std::string &device_target) { device_target_ = device_target; }
  /// \brief Get device target.
  std::string device_target() { return device_target_; };
  const std::vector<AnfNodePtr> &inputs() const { return inputs_; };
  /// \brief Get input if corresponding index.
  ///
  /// \param[in] inputs The inputs for SNode to calculate gradients.
  const AnfNodePtr &input(size_t i) const { return inputs_[i]; }
  /// \brief Get inputs size
  size_t size() { return inputs_.size(); }
  /// \brief Calculate Gradients of this SNode.
  ///
  /// \param[in] inputs The inputs for SNode to calculate gradients.
  std::vector<ValuePtr> operator()(const std::vector<ValuePtr> &inputs);

  MS_DECLARE_PARENT(SNode, AnfNode);

 private:
  PrimitivePtr primitive_;
  std::string device_target_;
  std::vector<AnfNodePtr> inputs_;
};

class MS_CORE_API VNode : public AnfNode {
 public:
  /// \brief Constructor.
  ///
  /// \param[in] value The value for VNode.
  /// \param[in] is_func_graph Whether wrapped value is func graph.
  explicit VNode(ValuePtr value, bool is_func_graph = false)
      : AnfNode(nullptr), value_(std::move(value)), is_func_graph_(is_func_graph) {}
  /// \brief Destructor.
  ~VNode() override = default;
  /// \brief Set value of SNode.
  /// \param[in] value.
  void set_value(const ValuePtr &value) { value_ = value; }
  /// \brief Get value of SNode.
  ValuePtr value() { return value_; }
  MS_DECLARE_PARENT(VNode, AnfNode);

 private:
  ValuePtr value_;
  bool is_func_graph_{false};
};

class MS_CORE_API PNode : public AnfNode {
 public:
  /// \brief Constructor.
  ///
  /// \param[in] value The value for VNode.
  /// \param[in] func_graph The FuncGraph to which this AnfNode belongs.
  explicit PNode(const FuncGraphPtr &func_graph) : AnfNode(func_graph) {}
  /// \brief Destructor.
  ~PNode() override = default;
  void set_name(const std::string &name) { name_ = name; }
  void set_name(std::string &&name) { name_ = name; }
  const std::string &name() const { return name_; }
  bool has_default_param() { return value_ != nullptr; }
  ValuePtr default_param() { return value_; }
  void set_default_param(const ValuePtr &value) { value_ = value; }
  MS_DECLARE_PARENT(PNode, AnfNode);

 private:
  std::string name_;
  ValuePtr value_{nullptr};
};

/// \brief Whether primitive of SNode is specific primitive.
///
/// \param[in] node SNode for judge.
/// \param[in] value The primitive to compare.
MS_EXPORT bool IsPrimitiveSNode(const AnfNodePtr &node, const PrimitivePtr &value);

inline SNodePtr NewSNode(const PrimitivePtr &prim, std::vector<AnfNodePtr> &&inputs, const FuncGraphPtr &func_graph) {
  return std::make_shared<SNode>(prim, std::move(inputs), func_graph);
}
inline VNodePtr NewVNode(const ValuePtr &t) { return std::make_shared<VNode>(t); }

template <typename T, typename _ = typename std::enable_if<!std::is_base_of<Value, T>::value>::type>
inline VNodePtr NewVNode(const std::shared_ptr<T> &x) {
  return NewVNode(MakeValue(x));
}

template <typename T, typename _ = typename std::enable_if<!is_shared_ptr<T>::value>::type>
inline VNodePtr NewVNode(const T &x) {
  return NewVNode(MakeValue(x));
}
}  // namespace mindspore
#endif  // MINDSPORE_CORE_IR_EXEC_NODE_H
