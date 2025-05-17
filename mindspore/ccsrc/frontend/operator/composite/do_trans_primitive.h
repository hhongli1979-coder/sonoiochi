/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_DO_TRANS_PRIMITIVE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_DO_TRANS_PRIMITIVE_H_

#include <vector>
#include <string>
#include <memory>
#include <utility>
#include "ir/anf.h"
#include "ir/primitive.h"
#include "ops/op_def.h"
#include "frontend/ir/primitive_py.h"

namespace mindspore {
namespace prim {
using EvalFunc = std::function<abstract::AbstractBasePtr(const AnfNodePtr &)>;

class DoTransPrimitive final : public Primitive {
 public:
  explicit DoTransPrimitive(const PrimitivePtr &prim);
  ~DoTransPrimitive() override = default;
  MS_DECLARE_PARENT(DoTransPrimitive, Primitive)

  CNodePtr Run(const CNodePtr &cnode, const EvalFunc &eval_func, const FuncGraphPtr &fg);
  std::string op_name();
  void set_ignore_arg_handler(bool flag);

 private:
  void Init();
  AnfNodePtrList GetInputs(const CNodePtr &cnode, const EvalFunc &eval_func, const FuncGraphPtr &fg);
  void GenerateInitArgsForPrimitivePy(AnfNodePtrList *input_nodes);
  void GenerateCallArgsForPrimitivePy(const AnfNodePtrList &args_list, const EvalFunc &eval_func,
                                      AnfNodePtrList *input_nodes);
  void ArgHandler(const EvalFunc &eval_func, const FuncGraphPtr &fg, AnfNodePtrList *input_nodes);
  void TypeCast(const EvalFunc &eval_func, const FuncGraphPtr &fg, AnfNodePtrList *input_nodes);
  void DoSignature(const EvalFunc &eval_func, const FuncGraphPtr &fg, const AnfNodePtr &old_cnode,
                   AnfNodePtrList *input_nodes);

  std::string op_name_;
  bool ignore_arg_handler_{false};
  ops::OpDefPtr op_def_{nullptr};
  PrimitivePyPtr attached_prim_py_{nullptr};
  PrimitivePtr prim_func_{nullptr};
};
using DoTransPrimitivePtr = std::shared_ptr<DoTransPrimitive>;

bool ValidateArgsType(const abstract::AbstractBasePtr &abs_arg, ops::OP_DTYPE type_arg);
bool ValidateArgOptional(const abstract::AbstractBasePtr &abs_arg, const ops::OpInputArg &input_arg);
bool MatchPrimitiveArgType(const abstract::AbstractBasePtr &abs, const ops::OpInputArg &input_arg);
}  // namespace prim
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_DO_TRANS_PRIMITIVE_H_
