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

#ifndef MINDSPORE_CORE_EXPANDER_IRBUILDER_H_
#define MINDSPORE_CORE_EXPANDER_IRBUILDER_H_
#include <memory>
#include <string>
#include "ir/func_graph.h"
#include "expander/node.h"
#include "expander/emitter.h"
#include "expander/expander_infer.h"

namespace mindspore {
namespace expander {
/// \brief IRBuilder is the basic class of expander operator description.
class MS_CORE_API IRBuilder {
 public:
  /// \brief Constructor.
  ///
  /// \param[in] name The expander name.
  /// \param[in] infer_ptr The ExpanderInfer that emitter use.
  IRBuilder(const std::string &name, const ExpanderInferPtr &infer_ptr);

  /// \brief Destructor.
  virtual ~IRBuilder() = default;

  /// \brief Build a FuncGraph with given inputs.
  ///
  /// \param[in] func_graph The FuncGraph to build.
  /// \param[in] inputs The inputs of graph.
  /// \param[in] attrs The attrs of original CNode.
  /// \return the output Node of expanded graph.
  NodePtr Build(const FuncGraphPtr &func_graph, const NodePtrList &inputs, const DAttr &attrs);

  std::string name() const { return name_; }
  FuncGraphPtr func_graph() const { return func_graph_; }

 protected:
  class Validator;
  using ValidatorPtr = std::unique_ptr<Validator>;

  /// \brief Describe details of this operator
  virtual NodePtrList Expand(const NodePtrList &inputs) = 0;

  virtual bool Prepare(const NodePtrList &inputs) { return true; }
  virtual void PostProcess(const NodePtrList &inputs, const NodePtr &output) {}

  ValuePtr GetAttr(const std::string &attr) const;

  std::string name_;
  EmitterPtr op{nullptr};
  FuncGraphPtr func_graph_{nullptr};

 private:
  // bind the original primitive's attrs.
  const DAttr *attrs_{nullptr};
};
using IRBuilderPtr = std::shared_ptr<IRBuilder>;
}  // namespace expander
}  // namespace mindspore
#endif  // MINDSPORE_CORE_EXPANDER_IRBUILDER_H_
