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

#include "expander/irbuilder.h"
#include <memory>
#include <vector>
#include <utility>
#include "ops/primitive_c.h"
#include "ir/func_graph.h"
#include "utils/anf_utils.h"

namespace mindspore {
namespace expander {
IRBuilder::IRBuilder(const std::string &name, const ExpanderInferPtr &infer_ptr)
    : name_(name), op(std::make_shared<Emitter>(this, infer_ptr)) {}

NodePtr IRBuilder::Build(const FuncGraphPtr &func_graph, const NodePtrList &inputs, const DAttr &attrs) {
  MS_EXCEPTION_IF_NULL(func_graph);
  func_graph_ = func_graph;
  attrs_ = &attrs;

  if (!Prepare(inputs)) {
    return nullptr;
  }

  auto outputs = Expand(inputs);
  if (outputs.empty()) {
    MS_LOG(INFO) << "The outputs of " << name_ << " is empty.";
    return nullptr;
  }

  auto output = (outputs.size() == 1) ? outputs[0] : op->MakeTuple(outputs);
  PostProcess(inputs, output);
  return output;
}

ValuePtr IRBuilder::GetAttr(const std::string &attr) const {
  if (auto iter = attrs_->find(attr); iter != attrs_->end()) {
    return iter->second;
  }
  return nullptr;
}
}  // namespace expander
}  // namespace mindspore
