/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <map>
#include <string>
#include <vector>
#include "common/common_test.h"
#include "include/registry/model_parser_registry.h"
#include "include/registry/pass_base.h"
#include "include/registry/pass_registry.h"
#include "ops/fusion/add_fusion.h"
#include "ops/addn.h"
#include "ops/custom.h"
#include "tools/converter/optimizer_manager.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ut/tools/converter/registry/parser/model_parser_test.h"

using mindspore::converter::ConverterParameters;
using mindspore::converter::kFmkTypeCaffe;
using mindspore::registry::POSITION_BEGIN;
namespace mindspore {
class PassRegistryTest : public mindspore::CommonTest {
 public:
  PassRegistryTest() = default;
  void SetUp() override {
    REG_MODEL_PARSER(kFmkTypeCaffe, TestModelParserCreator);
    auto model_parser = registry::ModelParserRegistry::GetModelParser(kFmkTypeCaffe);
    if (model_parser == nullptr) {
      return;
    }
    ConverterParameters converter_parameters;
    func_graph_ = model_parser->Parse(converter_parameters);
  }
  api::FuncGraphPtr func_graph_ = nullptr;
};

TEST_F(PassRegistryTest, TestRegistry) {
  auto schedule_task = registry::PassRegistry::GetOuterScheduleTask(POSITION_BEGIN);
  ASSERT_EQ(schedule_task.size(), 2);
  std::vector<registry::PassBasePtr> passes;
  auto pass1 = registry::PassRegistry::GetPassFromStoreRoom("Test1Fusion");
  ASSERT_NE(pass1, nullptr);
  passes.push_back(pass1);
  auto pass2 = registry::PassRegistry::GetPassFromStoreRoom("Test2Fusion");
  ASSERT_NE(pass2, nullptr);
  passes.push_back(pass2);
  ASSERT_NE(func_graph_, nullptr);
  for (auto &pass : passes) {
    auto ret = pass->Execute(func_graph_);
    ASSERT_EQ(ret, true);
  }
  std::vector<CNodePtr> cnode_list;
  auto node_list = api::FuncGraph::TopoSort(func_graph_->get_return());
  for (auto &node : node_list) {
    ASSERT_NE(node, nullptr);
    if (node->isa<CNode>()) {
      cnode_list.push_back(node->cast<CNodePtr>());
    }
  }
  ASSERT_EQ(cnode_list.size(), 2);
  bool is_custom = opt::CheckPrimitiveType(cnode_list.front(), prim::kPrimCustom);
  ASSERT_EQ(is_custom, true);
  auto custome_prim = GetValueNode<std::shared_ptr<ops::Custom>>(cnode_list.front()->input(0));
  ASSERT_NE(custome_prim, nullptr);
  auto type = custome_prim->get_type();
  ASSERT_EQ(type, std::string("Custom_AddN"));
  bool is_return = opt::CheckPrimitiveType(cnode_list.back(), prim::kPrimReturn);
  ASSERT_EQ(is_return, true);
}
}  // namespace mindspore
