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
#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_COMPOSITE_COMPOSITE_EXPANDER_H_
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_COMPOSITE_COMPOSITE_EXPANDER_H_

#include <map>
#include <vector>
#include <utility>
#include "ir/anf.h"
#include "pipeline/pynative/composite/composite_irbuilder.h"

namespace mindspore {
namespace expander {
namespace composite {
constexpr auto kCompFuncGraph = "comp_func_graph";
constexpr auto kOrigOutSize = "orig_out_size";   // size of original composite graph's output
constexpr auto kOrigOutIdx = "orig_out_idx";     // index of original composite graph's output
constexpr auto kCompOutIdx = "comp_output_idx";  // [orig-out] + [meta-op-out]

class CompositeExpander {
 public:
  CompositeExpander() = default;
  virtual ~CompositeExpander() = default;

  NodePtrList ExtractInputs(const CNodePtr &cnode, const CompositeIRBuilder *ir_builder,
                            const FuncGraphPtr &func_graph);
  AnfNodePtr Run(const AnfNodePtr &node);
};
}  // namespace composite
}  // namespace expander
AnfNodePtr TryExpandCompositeNode(const AnfNodePtr &node);
FuncGraphPtr InnerOutputExtend(const FuncGraphPtr &orig_fg);
void InnerOutputExtendV2(const FuncGraphPtr &new_fg);

AnfNodePtrList InnerInputExtend(const FuncGraphPtr &orig_fg);
void InsertParamIfNew(const AnfNodePtr &todo_in, AnfNodePtrList &new_param);
#if 1
class CompExpanderFuncGraphFactory {
 public:
  static CompExpanderFuncGraphFactory &Instance() {
    static CompExpanderFuncGraphFactory instance{};
    return instance;
  }

  FuncGraphPtr GetFuncGraph(const std::string &uni_key) {
    auto iter = registry().find(uni_key);
    return (iter == registry().end()) ? nullptr : iter->second;
  }

  void RegFuncGraph(const std::string &uni_key, const FuncGraphPtr &func_graph) { 
    registry()[uni_key] = func_graph;
  }

 private:
  HashMap<std::string, FuncGraphPtr> &registry() const {
    static HashMap<std::string, FuncGraphPtr> reg;
    return reg;
  }
};
#else
class CompExpanderFuncGraphFactory {
 public:
  static CompExpanderFuncGraphFactory &Instance() {
    static CompExpanderFuncGraphFactory instance{};
    return instance;
  }

  FuncGraphPtr GetFuncGraph(size_t uni_key) {
    auto iter = registry().find(uni_key);
    return (iter == registry().end()) ? nullptr : iter->second;
  }

  void RegFuncGraph(size_t uni_key, const FuncGraphPtr &func_graph) { 
    registry()[uni_key] = func_graph;
  }

 private:
  HashMap<size_t, FuncGraphPtr> &registry() const {
    static HashMap<size_t, FuncGraphPtr> reg;
    return reg;
  }
};
#endif
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_COMPOSITE_COMPOSITE_EXPANDER_H_
