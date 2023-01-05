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
#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_COMPOSITE_COMPOSITE_IRBUILDER_H_
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_COMPOSITE_COMPOSITE_IRBUILDER_H_

#include <memory>
#include <vector>
#include <string>
#include <map>
#include <functional>

#include "expander/node.h"
#include "expander/emitter.h"
#include "utils/hash_map.h"

namespace mindspore {
namespace expander {
namespace composite {
class CompositeIRBuilder : public Emitter {
 public:
  CompositeIRBuilder(const std::string &name, const FuncGraphPtr &func_graph, const ExpanderInferPtr &infer)
      : Emitter(func_graph, infer, std::make_shared<Scope>(std::string("Composite/") + name)), name_(name) {}

  /// \brief Run irbuilder to generate a graph
  bool Run(const NodePtrList &inputs, const DAttr &attrs, CNodePtrList *outputs);

  ValuePtr GetAttr(const std::string &attr) const;
  template <typename S>
  S GetAttr(const std::string &attr) const {
    return GetValue<S>(GetAttr(attr));
  }
  const DAttr &GetAttrs() const { return *attrs_ptr_; }
  NodePtr GetInput(size_t i) const;
  const NodePtrList &GetInputs() const { return *inputs_ptr_; }

  // For node that has single output
  ShapeVector GetShape(const NodePtr &node) const { return node->shape(); }
  // For node that has multiple outputs
  std::vector<ShapeVector> GetShapes(const NodePtr &node) const { return node->shapes(); }
  TypePtr GetDtype(const NodePtr &node) const { return node->dtype(); }
  TypeId GetDtypeId(const NodePtr &node) const { return GetDtype(node)->type_id(); }
  ValuePtr GetAttr(const NodePtr &node, const std::string &attr) const;
  int64_t GetSize(const NodePtr &node) const;

  std::string name() const { return name_; }

 protected:
  std::string name_;
  const NodePtrList *inputs_ptr_{nullptr};
  const DAttr *attrs_ptr_{nullptr};
};
using CompositeIRBuilderPtr = std::shared_ptr<CompositeIRBuilder>;

using CompositeIRBuilderFunc = std::function<NodePtrList(const CompositeIRBuilder *)>;
class CompositeIRBuilderFactory {
 public:
  static CompositeIRBuilderFactory &Instance() {
    static CompositeIRBuilderFactory instance{};
    return instance;
  }
  const CompositeIRBuilderFunc &GetBuilder(const std::string &name) { return builders()[name]; }
  void RegBuilder(const std::string &name, const CompositeIRBuilderFunc &func) { builders()[name] = func; }
  bool HasOp(const std::string &name) const { return builders().count(name) != 0; }

 private:
  HashMap<std::string, CompositeIRBuilderFunc> &builders() const {
    static HashMap<std::string, CompositeIRBuilderFunc> builder_map;
    return builder_map;
  }
};

class CompositeIRBuilderRegHelper {
 public:
  explicit CompositeIRBuilderRegHelper(const std::string &name) : name_(name) {}
  ~CompositeIRBuilderRegHelper() = default;
  const CompositeIRBuilderRegHelper &SetBody(const CompositeIRBuilderFunc &func) const {
    CompositeIRBuilderFactory::Instance().RegBuilder(name_, func);
    return *this;
  }

 private:
  std::string name_;
};

#define COMPOSITE_EXPANDER_JOIN(x, y) x##y
#define COMPOSITE_EXPANDER_UNIQUE_NAME(prefix, cnt) COMPOSITE_EXPANDER_JOIN(prefix, cnt)
#define REG_COMPOSITE_BUILDER(name)                                                            \
  const CompositeIRBuilderRegHelper COMPOSITE_EXPANDER_UNIQUE_NAME(g_composite, __COUNTER__) = \
    CompositeIRBuilderRegHelper(name)
}  // namespace composite
}  // namespace expander
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_COMPOSITE_COMPOSITE_IRBUILDER_H_
