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
#include <utility>
#include <vector>
#include <string>

#include "ir/dtype.h"
#include "ir/meta_func_graph.h"
#include "frontend/operator/composite/multitype_funcgraph.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
using ArgsPairList = std::vector<std::pair<AnfNodePtr, TypePtr>>;

class Reduce : public MetaFuncGraph {
 public:
  explicit Reduce(string& name): MetaFuncGraph(name){
  }
  ~Reduce() override = default;
  MS_DECLARE_PARENT(Reduce, MetaFuncGraph);
  FuncGraphPtr GenerateFromTypes(const TypePtrList &args_abs_list) override;
 private:
  AnfNodePtr TupleReduceNoInit(const std::shared_ptr<Tuple> &type, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs);
  AnfNodePtr TupleReduce(const std::shared_ptr<Tuple> &type, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs);
  AnfNodePtr ListReduceNoInit(const std::shared_ptr<List> &type, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs);
  AnfNodePtr ListReduce(const std::shared_ptr<List> &type, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs);
  AnfNodePtr Make(const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs);
  //void Init(){
    //name_ = "reduce";
    //signatures_ =
      // def reduce(func:read, *args:ref):
      //std::vector<Signature>({{"func", SignatureEnumRW::kRWRead, SignatureEnumKind::kKindDefault},
                              //{"args", SignatureEnumRW::kRWRef, SignatureEnumKind::kKindVarPositional}});
  //}
};
}  // namespace prim
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_REDUCE_H_