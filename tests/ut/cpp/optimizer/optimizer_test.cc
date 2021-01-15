/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <memory>

#include "common/common_test.h"
#include "common/py_func_graph_fetcher.h"

#include "ir/anf.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/cse_pass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/irpass.h"
#include "debug/draw.h"
#include "frontend/optimizer/irpass/env_item_eliminate.h"

namespace mindspore {
namespace opt {
using Var = mindspore::Var;

class TestOptOptimizer : public UT::Common {
 public:
  TestOptOptimizer() : getPyFun("gtest_input.optimizer.opt_test", true), irpass() {}
  UT::PyFuncGraphFetcher getPyFun;
  irpass::OptimizeIRPassLib irpass;
};

static FuncGraphPtr MakeFuncGraph(const PrimitivePtr prim, uint64_t nparam) {
  // build the func_graph manually, eg:
  // MakeFuncGraph(std::make_shared<Primitive>("scalar_add"), 2) means:
  /* python source code:
   * @mindspore
   * def f(x, y):
   *     return x + y
   */
  FuncGraphPtr func_graph = std::make_shared<FuncGraph>();
  std::vector<AnfNodePtr> inputs;
  inputs.push_back(NewValueNode(prim));
  for (uint64_t i = 0; i < nparam; i++) {
    inputs.push_back(func_graph->add_parameter());
  }
  CNodePtr cnode_prim = func_graph->NewCNode(inputs);
  inputs.clear();
  inputs.push_back(NewValueNode(prim::kPrimReturn));
  inputs.push_back(cnode_prim);
  CNodePtr cnode_return = func_graph->NewCNode(inputs);
  func_graph->set_return(cnode_return);
  return func_graph;
}

TEST_F(TestOptOptimizer, test_step_opt) {
  FuncGraphPtr before = getPyFun("test_expendJ");

  ASSERT_TRUE(nullptr != before);
  pipeline::ResourcePtr res = std::make_shared<pipeline::Resource>();
  std::shared_ptr<Optimizer> optimizer = Optimizer::MakeOptimizer("ut_test", res,
                                                                  {{"main",
                                                                    {
                                                                      // Branch culling
                                                                      irpass.switch_simplify_,

                                                                      // Safe inlining
                                                                      irpass.arithmetic_simplify_,
                                                                      irpass.inline_,
                                                                    }},
                                                                   {"grad", {irpass.expand_jprim_}},
                                                                   {"cse", OptPassConfig(CSEPass(false))}},
                                                                  true);
  EXPECT_TRUE(optimizer.get() != nullptr);

  auto after = optimizer->step(before);

  draw::Draw("optimizer_test_expendJ_before.dot", before);
  draw::Draw("optimizer_test_expendJ_after.dot", after);
}

class TestEnvEliminator : public UT::Common {
 public:
  TestEnvEliminator() {}
};

TEST_F(TestEnvEliminator, test_elim_env) {
  std::cout << "Graph construct start" << std::endl;
  FuncGraphPtr func_graph1 = MakeFuncGraph(prim::kPrimMakeTuple, 2);
  FuncGraphPtr func_graph2 = MakeFuncGraph(prim::kPrimMakeTuple, 2);
  FuncGraphPtr func_graph3 = MakeFuncGraph(prim::kPrimMakeTuple, 2);
  FuncGraphPtr func_graph4 = MakeFuncGraph(prim::kPrimMakeTuple, 2);
  // create true branch graph
  FuncGraphPtr switch_true_graph = MakeFuncGraph(prim::kPrimMakeTuple, 3);
  auto true_branch_make_tuple = switch_true_graph->output()->cast<CNodePtr>();
  true_branch_make_tuple->set_input(2, NewValueNode(func_graph1));
  true_branch_make_tuple->set_input(3, NewValueNode(func_graph2));
  // create false branch graph
  FuncGraphPtr switch_false_graph = MakeFuncGraph(prim::kPrimMakeTuple, 3);
  auto false_branch_make_tuple = switch_false_graph->output()->cast<CNodePtr>();
  false_branch_make_tuple->set_input(2, NewValueNode(func_graph3));
  false_branch_make_tuple->set_input(3, NewValueNode(func_graph4));
  // create switch
  FuncGraphPtr switch_func_graph = MakeFuncGraph(prim::kPrimSwitch, 3);
  auto switch_node = switch_func_graph->output()->cast<CNodePtr>();
  switch_node->set_input(2, NewValueNode(switch_true_graph));
  switch_node->set_input(3, NewValueNode(switch_false_graph));
  // create switch call
  auto switch_call = switch_func_graph->NewCNode({switch_node});
  // create tuple_getitem
  auto tuple_item1 = switch_func_graph->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), switch_call, NewValueNode(MakeValue<int64_t>(1))});
  // create graph1,2,3,4 call
  auto outer_call = switch_func_graph->NewCNode({tuple_item1});
  // create tuple_getitem
  auto tuple_item2 = switch_func_graph->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), outer_call, NewValueNode(MakeValue<int64_t>(1))});
  switch_func_graph->set_output(tuple_item2);
  std::vector<CNodePtr> path;
  std::cout << "Graph construct finish" << std::endl;
  DumpIR("test_elim_env.ir", switch_func_graph);
  auto real_node_pairs = opt::irpass::internal::GetRealNode(tuple_item2, switch_func_graph->get_return(), &path);
  // expect ret is {{parameter, make_tuple}x2}
  EXPECT_TRUE(real_node_pairs.size() == 2);
  for (auto param : real_node_pairs) {
    auto input_index = opt::irpass::internal::GetInputIndex(param.first, param.second->cast<CNodePtr>());
    EXPECT_TRUE(input_index == 2);
    EXPECT_TRUE(param.first->isa<Parameter>());
    EXPECT_TRUE(IsPrimitiveCNode(param.second, prim::kPrimMakeTuple));
  }
}
}  // namespace opt
}  // namespace mindspore
