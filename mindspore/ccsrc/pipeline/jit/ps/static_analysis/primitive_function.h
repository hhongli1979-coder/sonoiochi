/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_PS_STATIC_ANALYSIS_PRIMITIVE_FUNCTION_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_PS_STATIC_ANALYSIS_PRIMITIVE_FUNCTION_H_

#include <string>

#include "ir/anf.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "pybind_api/ir/primitive_py.h"
#include "include/common/utils/primfunc_utils.h"
#include "mindspore/ops/op_def/framework_ops.h"

namespace mindspore {
namespace prim {
class DoTransPrimitiveFunction : public Primitive {
 public:
  explicit DoTransPrimitiveFunction(const std::string &prim_name, bool use_signature = true)
      : Primitive("T-Prim-" + prim_name),
        prim_name_(prim_name),
        prim_func_(std::make_shared<Primitive>(prim_name)),
        use_signature_(use_signature) {}

  explicit DoTransPrimitiveFunction(const PrimitivePyPtr &prim_py, bool use_signature = true)
      : Primitive("T-PrimPy-" + prim_py->name()),
        prim_name_(prim_py->name()),
        prim_func_(std::make_shared<Primitive>(prim_py->name())),
        prim_py_(prim_py),
        use_signature_(use_signature) {}

  ~DoTransPrimitiveFunction() override = default;

  MS_DECLARE_PARENT(DoTransPrimitiveFunction, Primitive)

  using EvalFunc = std::function<abstract::AbstractBasePtr(const AnfNodePtr &)>;
  CNodePtr DoTransform(const AnfNodePtrList &cnode_inputs, const EvalFunc &eval_func, const FuncGraphPtr &fg);
  AnfNodePtrList GetDoTransInputsByPrimInstance(const AnfNodePtrList &call_args_list,
                                                const AnfNodePtr &prim_instance_node, const EvalFunc &eval_func,
                                                const FuncGraphPtr &fg);

 private:
  // Before calling public method of DoTransPrimitiveFunction, InitOpDef must be called at first.
  void InitOpDef();
  void AddLabels() const;
  void AddSignatures(const std::vector<Signature> &signatures) const;
  AnfNodePtrList GetArgsList(const AnfNodePtrList &cnode_inputs, const EvalFunc &eval_func,
                             const FuncGraphPtr &fg) const;
  AnfNodePtrList GenerateInitArgsForPrimitivePy() const;
  AnfNodePtrList GenerateCallArgsForPrimitivePy(const AnfNodePtrList &cnode_inputs) const;
  AnfNodePtr DoArgHandler(const ops::OpInputArg &op_arg, const AnfNodePtr &node, const EvalFunc &eval_func,
                          const FuncGraphPtr &fg) const;
  AnfNodePtr DoTypeCast(const ops::OpInputArg &op_arg, const AnfNodePtr &node, const abstract::AbstractBasePtr &abs,
                        const FuncGraphPtr &fg) const;
  AnfNodePtrList GenerateDefaultArgs(const AnfNodePtrList &args_list, const EvalFunc &eval_func, const FuncGraphPtr &fg,
                                     bool check_init) const;
  void DoSignatureForCallArgs(const EvalFunc &eval_func, const FuncGraphPtr &fg, AnfNodePtrList *args_list);

  std::string prim_name_;
  PrimitivePtr prim_func_{nullptr};
  PrimitivePyPtr prim_py_{nullptr};
  bool use_signature_{true};
  ops::OpDefPtr op_def_{nullptr};
  std::vector<ops::OpInputArg> op_init_args_;
  std::vector<ops::OpInputArg> op_call_args_;
};
using DoTransPrimitiveFunctionPtr = std::shared_ptr<DoTransPrimitiveFunction>;

bool ValidateArgsType(const abstract::AbstractBasePtr &abs_arg, ops::OP_DTYPE type_arg);
bool ValidateArgOptional(const abstract::AbstractBasePtr &abs_arg, const ops::OpInputArg &input_arg);
bool HasAbstractUndetermined(const abstract::AbstractBasePtr &abs);
ValuePtr GetArgDefaultValue(const std::string &prim_name, const std::string &arg_name);
}  // namespace prim
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_PS_STATIC_ANALYSIS_PRIMITIVE_FUNCTION_H_
