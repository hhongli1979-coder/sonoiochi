/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_REDUCE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_REDUCE_H_

#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "frontend/operator/composite/multitype_funcgraph.h"
#include "ir/dtype.h"
#include "ir/meta_func_graph.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {

class Reduce : public MetaFuncGraph {
 public:
  explicit Reduce(string &name) : MetaFuncGraph(name) {}
  ~Reduce() override = default;
  MS_DECLARE_PARENT(Reduce, MetaFuncGraph);
  FuncGraphPtr GenerateFromTypes(const TypePtrList &args_abs_list) override;

 private:
  AnfNodePtr Make(const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg, const AnfNodePtrList &args,
                  const TypePtr &types_first);
  AnfNodePtr SequenceReduce(const TypePtr &type, const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg,
                            const AnfNodePtrList &args);
  AnfNodePtr SequenceReduceNoInit(const TypePtr &type, const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg,
                                  const AnfNodePtrList &args);
  inline PrimitivePtr GetPrimSequenceGetItem(const TypePtr &type);
  inline size_t VerifyArgsAndGetElementsSize(const TypePtr &type);
  AnfNodePtr DictionaryReduce(const TypePtr &type, const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg,
                              const AnfNodePtrList &args);
};
}  // namespace prim
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_REDUCE_H_
