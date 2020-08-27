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
#include "common/backend_common_test.h"
#include "common/py_func_graph_fetcher.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/pass/convert_attr_int64_to_int.h"

namespace mindspore {
namespace opt {
class TestHWConvertAttrInt64ToInt : public BackendCommon {
 public:
  TestHWConvertAttrInt64ToInt() : getPyFun_("gtest_input.pre_activate.convert_const_input_test", true) {}
  ~TestHWConvertAttrInt64ToInt() override = default;

  AnfNodePtr GetOp(const FuncGraphPtr &fg) {
    auto ret = fg->get_return();
    auto make_tuple = ret->input(1);
    return make_tuple->cast<CNodePtr>()->input(1);
  }

 public:
  UT::PyFuncGraphFetcher getPyFun_;
};

TEST_F(TestHWConvertAttrInt64ToInt, test_int64_to_int) {
  FuncGraphPtr g = getPyFun_.CallAndParseRet("test_convert_reshape_input_to_attr", "before");
  ASSERT_TRUE(g != nullptr);
  std::vector<int> shp_x{2, 3};
  auto x_abstract = std::make_shared<abstract::AbstractTensor>(kFloat32, shp_x);
  AbstractBasePtrList args_spec_list{x_abstract};
  auto kg = GetKernelGraph(g, args_spec_list);
  ASSERT_TRUE(kg != nullptr);
  auto op = GetOp(kg);
  int64_t int64_attr = 1;
  AnfAlgo::SetNodeAttr("attr_int64", MakeValue(int64_attr), op);
  auto optimizer = std::make_shared<opt::GraphOptimizer>();
  auto pm = std::make_shared<opt::PassManager>();
  pm->AddPass(std::make_shared<opt::ConvertAttrInt64ToInt>());
  optimizer->AddPassManager(pm);
  FuncGraphPtr new_graph = optimizer->Optimize(kg);
  op = GetOp(new_graph);
  auto cnode = op->cast<CNodePtr>();
  auto prim = AnfAlgo::GetCNodePrimitive(cnode);
  auto value = prim->GetAttr("attr_int64");
  EXPECT_TRUE(value->isa<Int32Imm>());
  EXPECT_EQ(1, GetValue<int32_t>(value));
}
}  // namespace opt
}  // namespace mindspore
