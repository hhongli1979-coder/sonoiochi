/*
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPERATOR_META_DSL_COMMON_META_IMPL_H_
#define MINDSPORE_CCSRC_FRONTEND_OPERATOR_META_DSL_COMMON_META_IMPL_H_

#include <string>
#include <map>
#include <set>
#include <stack>
#include <memory>
#include <unordered_map>
#include "ops/op_def.h"
#include "frontend/operator/ops.h"
#include "frontend/operator/meta_dsl/common/utils.h"
#include "frontend/operator/meta_dsl/common/meta_func_builder.h"

namespace mindspore::meta {
using namespace prim;
using NodePtr = AnfNodePtr;
using NodePtrList = AnfNodePtrList;
using BlockFunc = std::function<void()>;
using CheckFunc = std::function<void(const PrimitivePtr &, const std::vector<AbstractBasePtr> &)>;

class MetaImpl : public MetaFuncGraph {
 public:
  explicit MetaImpl(const std::string &name) : MetaFuncGraph(name + "MetaImpl"), name_(name) {}
  ~MetaImpl() override = default;
  MS_DECLARE_PARENT(MetaImpl, MetaFuncGraph)
  void SetPrim(const PrimitivePtr &prim);
  PrimitivePtr GetPrim() const;
  FuncGraphPtr GenerateFuncGraph(const AbstractBasePtrList &input_args) override;
  virtual void GenerateFunction() = 0;

 protected:
  /*
    Name: DefineInputs
    Brief: Define inputs for function op.
    Example: DefineInputs(), DefineInputs(x, y, z)
  */
#define Prim(name) kPrim##name
  /*
    Name: Value
    Brief: Create a node with value. It supports int, float, bool, char*,  and other types allowed by MakeValue.
    Example: Value(0), Value(1.0), Value(true), Value("valid"), Value<int32_t>(100), Value(kNone)
  */
  template <typename S, typename U = typename ImmTraits<S>::type::element_type>
  inline ValueNodePtr Value(S value) {
    if (std::is_same_v<S, int>) {
      // int defaults to Int64.
      return NewValueNode(std::make_shared<Int64Imm>(static_cast<int64_t>(value)));
    }
    return NewValueNode(std::make_shared<U>(value));
  }
  inline ValueNodePtr Value(const ValuePtr &value) { return NewValueNode(value); }
  inline ValueNodePtr Value(const std::vector<ValuePtr> &v) { return NewValueNode(std::make_shared<ValueTuple>(v)); }
  inline ValueNodePtr Value(std::initializer_list<ValuePtr> v) { return NewValueNode(std::make_shared<ValueTuple>(v)); }
  /*
    Name: Call
    Brief: Create a call node, whose first input is usually a Primitive.
    Example: Call(Prim(Add), x, y), Call(Prim(Rank), x)
  */
  template <typename... TArgs>
  inline NodePtr Call(const PrimitivePtr &prim, const TArgs &...args) {
    NodePtr prim_node = nullptr;
    if (ops::IsPrimitiveFunction(prim->name())) {
      prim_node = NewValueNode(std::make_shared<prim::DoTransPrimitiveFunction>(prim));
    } else {
      prim_node = NewValueNode(prim);
    }
    NodePtrList nodes = {prim_node, args...};
    return NewNode(nodes);
  }
  template <typename... TArgs>
  inline NodePtr Call(const TArgs &...args) {
    NodePtrList nodes = {args...};
    return NewNode(nodes);
  }
  /*
    Name: Return
    Brief: Set output.
    Example: Return(out)
  */
  void Return(const NodePtr &output);
  /*
    Name: If
    Brief: if-else expression.
    Example:
      # python                       // cpp
      if condition:                  auto true_case = [&]() { Return(x); };
        return x         -->         auto false_case = [&]() { Return(y); };
      return y                       auto out = If(condition, true_case, false_case, (x, y))
  */
#define If(cond, true_case, false_case, params) IF_IMPL(cond, true_case, false_case, params)
  /*
    Name: Tuple
    Brief: Create a new tuple, such as (x, y).
    Example: Tuple(x, y)
  */
  template <typename... TArgs>
  inline NodePtr Tuple(const TArgs &...args) {
    return Call(NewValueNode(prim::kPrimMakeTuple), args...);
  }
  /*
    Name: List
    Brief: Create a new list, such as [0, 1, 2].
    Example: List(NewValue(0), NewValue(1), NewValue(2))
  */
  template <typename... TArgs>
  inline NodePtr List(const TArgs &...args) {
    return Call(NewValueNode(prim::kPrimMakeList), args...);
  }
  /*
    Name: Equal
    Brief: x == y
    Example: Equal(x, y)
  */
  NodePtr Equal(const NodePtr &x, const NodePtr &y);
  /*
    Name: NotEqual
    Brief: x != y
    Example: NotEqual(x, y)
  */
  NodePtr NotEqual(const NodePtr &x, const NodePtr &y);
  /*
    Name: Greater
    Brief: x > y
    Example: Greater(x, y)
  */
  NodePtr Greater(const NodePtr &x, const NodePtr &y);
  /*
    Name: Less
    Brief: x < y
    Example: Less(x, y)
  */
  NodePtr Less(const NodePtr &x, const NodePtr &y);
  /*
    Name: GreaterEqual
    Brief: x >= y
    Example: GreaterEqual(x, y)
  */
  NodePtr GreaterEqual(const NodePtr &x, const NodePtr &y);
  /*
    Name: LessEqual
    Brief: x <= y
    Example: LessEqual(x, y)
  */
  NodePtr LessEqual(const NodePtr &x, const NodePtr &y);
  /*
    Name: GetItem
    Brief: x[y]
    Example: GetItem(x, y)
  */
  NodePtr GetItem(const NodePtr &x, const NodePtr &y);
  /*
    Name: SetItem
    Brief: x[y] = z
    Example: SetItem(x, y, z)
  */
  NodePtr SetItem(const NodePtr &x, const NodePtr &y, const NodePtr &z);
  /*
    Name: IsNone
    Brief: x is None
    Example: IsNone(x)
  */
  NodePtr IsNone(const NodePtr &node);
  /*
    Name: IsNotNone
    Brief: x is not None
    Example: IsNotNone(x)
  */
  NodePtr IsNotNone(const NodePtr &node);
  /*
    Name: And
    Brief: x and y
    Example: And(x, y)
  */
  NodePtr And(const NodePtr &x, const NodePtr &y);
  /*
    Name: Or
    Brief: x or y
    Example: Or(x, y)
  */
  NodePtr Or(const NodePtr &x, const NodePtr &y);
  /*
    Name: Not
    Brief: not x
    Example: Not(x)
  */
  NodePtr Not(const NodePtr &x);
  /*
    Name: Raise
    Brief: The inputs are exception type and exception log message.
    Example: Raise("ValueError", "Not support")
  */
  NodePtr Raise(const std::string &exception_type, const std::string &exception_msg);
  /*
    Name: IsInstance
    Brief: isinstance(x, cls), isinstance(x, (cls1, cls2))
    Example: IsInstance(x, cls), IsInstance(x, Tuple(cls1, cls2)), IsInstance(x, GetPyClass("Tensor"))
  */
  NodePtr IsInstance(const NodePtr &x, const NodePtr &cls);
  /*
    Name: GetPyClass
    Brief: Get python class object and use it with IsInstance.
           Currently only support "Tensor", "int", "float", "bool", "str", "tuple", "list", "dict".
    Example: GetPyClass("Tensor"), GetPyClass("int")
  */
  NodePtr GetPyClass(const std::string &name);
  /*
    Name: GetPyObj
    Brief: Get python object from the module.
    Example: GetPyObj("mindspore.common.dtype", "int32")
  */
  NodePtr GetPyObj(const std::string &module_name, const std::string &obj_name);
  /*
    Tools for implementing macro definitions, and they are basically not used during development.
  */
  NodePtr NewParam(const std::string &name);
  NodePtr IfCond(const NodePtr &condition, const BlockFunc &true_branch, const BlockFunc &false_branch,
                 const NodePtrList &args);
  void SetCheckFunc(const CheckFunc &check_func);

 private:
  void BeginFunc(size_t params_size, const std::string &func_name = "anonymous");
  FuncGraphPtr EndFunc();
  NodePtr NewNode(const NodePtrList &nodes);
  void CheckInputs(const AbstractBasePtrList &input_args) const;
  FuncGraphPtr BuildSubFunction(const std::string &func_name, const BlockFunc &sub_func, size_t n_args);
  void DumpIRForMetaDsl(const FuncGraphPtr &graph) const;

  PrimitivePtr prim_{nullptr};
  std::string name_;
  CheckFunc check_func_{nullptr};
  std::stack<MetaFuncBuilderPtr> func_builder_stack_;
};
using MetaImplPtr = std::shared_ptr<MetaImpl>;
using CreateFunc = std::function<std::shared_ptr<MetaImpl>()>;

bool IsMetaImpl(const std::string &name);
void AddMetaImpl(const std::string &name, const CreateFunc &creator);
MetaImplPtr CreateMetaImpl(const std::string &name);

class MetaImplRegHelper {
 public:
  MetaImplRegHelper(const std::string &name, const CreateFunc &creator) { AddMetaImpl(name, creator); }
  ~MetaImplRegHelper() = default;
};

#define REGISTER_FUNCTION_OP(name, check_func)                                \
  class name##MetaImpl : public MetaImpl {                                    \
   public:                                                                    \
    explicit name##MetaImpl() : MetaImpl(#name) { SetCheckFunc(check_func); } \
    ~name##MetaImpl() override = default;                                     \
    MS_DECLARE_PARENT(name##MetaImpl, MetaImpl)                               \
    void GenerateFunction() override;                                         \
  };                                                                          \
  static const MetaImplRegHelper meta_impl_helper_##name(#name, []() { return std::make_shared<name##MetaImpl>(); });
}  // namespace mindspore::meta
#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_META_DSL_COMMON_META_IMPL_H_
