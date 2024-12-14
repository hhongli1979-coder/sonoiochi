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

#define USE_DEPRECATED_API
#include "tools/converter/adapter/acl/mapper/argmin_fusion_mapper.h"
#include <memory>
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "src/common/log_util.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "ops_utils/op_utils.h"

namespace mindspore {
constexpr int kNumInputNum2 = 2;
class ArgminFusionMapperTest : public mindspore::CommonTest {
 public:
  ArgminFusionMapperTest() = default;
};

namespace {
CNodePtr AddReturn(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &return_inputs) {
  if (graph == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  if (return_inputs.empty()) {
    MS_LOG(ERROR) << "return node's input is empty!";
    return nullptr;
  }
  AnfNodePtr return_input;
  if (return_inputs.size() == 1) {
    return_input = return_inputs.front();
  } else {
    auto make_tuple_prim_ptr = std::make_shared<ops::MakeTuple>();
    if (make_tuple_prim_ptr == nullptr) {
      MS_LOG(ERROR) << "new MakeTuple failed";
      return nullptr;
    }
    auto prim_c = make_tuple_prim_ptr->GetPrim();
    if (prim_c == nullptr) {
      MS_LOG(ERROR) << "prim_c is nullptr!";
      return nullptr;
    }
    auto return_input_cnode = graph->NewCNode(prim_c, return_inputs);
    if (return_input_cnode == nullptr) {
      MS_LOG(ERROR) << "new make tuple cnode failed";
      return nullptr;
    }
    return_input_cnode->set_fullname_with_scope("return tuple");
    return_input = return_input_cnode;
  }
  auto return_prim = std::make_shared<ops::Return>();
  if (return_prim == nullptr) {
    MS_LOG(ERROR) << "create return primitive failed!";
    return nullptr;
  }
  auto return_prim_c = return_prim->GetPrim();
  if (return_prim_c == nullptr) {
    MS_LOG(ERROR) << "prim_c is nullptr!";
    return nullptr;
  }
  auto return_cnode = graph->NewCNode(return_prim_c, {return_input});
  if (return_cnode == nullptr) {
    MS_LOG(ERROR) << "create Return failed";
    return nullptr;
  }
  return_cnode->set_fullname_with_scope("Return");
  graph->set_return(return_cnode);
  return return_cnode;
}

CNodePtr InitArgminFusionNodeWithInputNum1(const FuncGraphPtr &func_graph) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  auto prim = std::make_shared<ops::ArgMinFusion>();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "argmin fusion prim is nullptr!";
    return nullptr;
  }
  prim->set_axis(1);
  prim->set_keep_dims(true);
  auto prim_c = clip_prim->GetPrim();
  if (prim_c == nullptr) {
    MS_LOG(ERROR) << "get prim_c failed, argmin fusion node prim_c is nullptr!";
    return nullptr;
  }
  AnfNodePtrList inputs = {};
  auto cnode = func_graph->NewCNode(prim_c, inputs);
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "create clip node failed, argmin fusion node node is nullptr!";
    return nullptr;
  }
  cnode->set_fullname_with_scope("argmin_fusion_node");
  auto abstract = std::make_shared<abstract::AbstractTensor>(kFloat32, ShapeVector{});
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "create argmin fusion node node abstract failed, abstract is nullptr!";
    return nullptr;
  }
  cnode->set_abstract(abstract);
  auto ret = AddReturn(func_graph, {cnode});
  if (ret == nullptr) {
    MS_LOG(ERROR) << "add return node failed!";
    return nullptr;
  }
  return cnode;
}

CNodePtr InitArgminFusionNodeWithInputNum2(const FuncGraphPtr &func_graph, const ParameterPtr &data) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  if (data == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  auto prim = std::make_shared<ops::ArgMinFusion>();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "argmin fusion prim is nullptr!";
    return nullptr;
  }
  prim->set_axis(1);
  prim->set_keep_dims(true);
  auto prim_c = clip_prim->GetPrim();
  if (prim_c == nullptr) {
    MS_LOG(ERROR) << "get prim_c failed, argmin fusion node prim_c is nullptr!";
    return nullptr;
  }
  AnfNodePtrList inputs = {data};
  auto cnode = func_graph->NewCNode(prim_c, inputs);
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "create clip node failed, argmin fusion node node is nullptr!";
    return nullptr;
  }
  cnode->set_fullname_with_scope("argmin_fusion_node");
  auto abstract = std::make_shared<abstract::AbstractTensor>(kFloat32, ShapeVector{});
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "create argmin fusion node node abstract failed, abstract is nullptr!";
    return nullptr;
  }
  cnode->set_abstract(abstract);
  auto ret = AddReturn(func_graph, {cnode});
  if (ret == nullptr) {
    MS_LOG(ERROR) << "add return node failed!";
    return nullptr;
  }
  return cnode;
}

CNodePtr InitArgminFusionNodeWithInputNum3(const FuncGraphPtr &func_graph, const ParameterPtr &data,
                                           const ParameterPtr &data1) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  if (data == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  if (data1 == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr!";
    return nullptr;
  }
  auto prim = std::make_shared<ops::ArgMinFusion>();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "argmin fusion prim is nullptr!";
    return nullptr;
  }
  prim->set_axis(1);
  prim->set_keep_dims(true);
  auto prim_c = clip_prim->GetPrim();
  if (prim_c == nullptr) {
    MS_LOG(ERROR) << "get prim_c failed, argmin fusion node prim_c is nullptr!";
    return nullptr;
  }
  AnfNodePtrList inputs = {data, data1};
  auto cnode = func_graph->NewCNode(prim_c, inputs);
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "create clip node failed, argmin fusion node node is nullptr!";
    return nullptr;
  }
  cnode->set_fullname_with_scope("argmin_fusion_node");
  auto abstract = std::make_shared<abstract::AbstractTensor>(kFloat32, ShapeVector{});
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "create argmin fusion node node abstract failed, abstract is nullptr!";
    return nullptr;
  }
  cnode->set_abstract(abstract);
  auto ret = AddReturn(func_graph, {cnode});
  if (ret == nullptr) {
    MS_LOG(ERROR) << "add return node failed!";
    return nullptr;
  }
  return cnode;
}
}  //  namespace

TEST_F(ArgminFusionMapperTest, ArgminFusionNodeMapperWithInputNum1) {
  // create funcgraph
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  // init argmin cnode
  auto cnode = InitArgminFusionNodeWithInputNum1(func_graph);
  // check init cnode
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), kNumInputNum2);
  // UT for func
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameArgMinFusion);
  ASSERT_NE(mapper, nullptr);
  auto status = mapper->Mapper(cnode);
  // check result
  ASSERT_EQ(status, lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), kNumInputNum2);
  // check input type
  auto cnode_input_1 = cnode->input(1);
  auto input_param = utils::isa<ParameterPtr>(cnode_input_1);
  ASSERT_EQ(input_param, true);
  auto cnode_input_0 = cnode->input(0);
  auto input_value_node = utils::isa<ValueNodePtr>(cnode_input_0);
  ASSERT_EQ(input_value_node, true);
  // check prim type
  auto is_true = opt::CheckPrimitiveType(cnode, prim::kPrimArgMin);
  ASSERT_EQ(is_true, true);
  // todo : check attrs size
  auto value_node = cnode->input(0)->cast<ValueNodePtr>();
  auto new_prim = GetValueNode<PrimitivePtr>(value_node);
  auto attr_size = new_prim->attrs().size();
  ASSERT_EQ(attr_size, 2);
  MS_LOG(INFO) << "PASS";
}

TEST_F(ArgminFusionMapperTest, ArgminFusionNodeMapperWithInputNum2) {
  // create funcgraph
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  auto data_param = opt::BuildIntValueParameterNode(func_graph, 0, "input_data");
  ASSERT_NE(data_param, nullptr);
  auto cnode = InitArgminFusionNodeWithInputNum2(func_graph, data_param);
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), kNumInputNum2);
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameArgMinFusion);
  ASSERT_NE(mapper, nullptr);
  auto status = mapper->Mapper(cnode);
  ASSERT_EQ(status, lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), kNumInputNum2);
  auto cnode_input_1 = cnode->input(1);
  auto input_param = utils::isa<ParameterPtr>(cnode_input_1);
  ASSERT_EQ(input_param, true);
  auto cnode_input_0 = cnode->input(0);
  auto input_value_node = utils::isa<ValueNodePtr>(cnode_input_0);
  ASSERT_EQ(input_value_node, true);
  auto is_true = opt::CheckPrimitiveType(cnode, prim::kPrimArgMin);
  ASSERT_EQ(is_true, true);
  auto value_node = cnode->input(0)->cast<ValueNodePtr>();
  auto new_prim = GetValueNode<PrimitivePtr>(value_node);
  auto attr_size = new_prim->attrs().size();
  ASSERT_EQ(attr_size, 2);
  MS_LOG(INFO) << "PASS";
}

TEST_F(ArgminFusionMapperTest, ArgminFusionNodeMapperWithInputNum3) {
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  auto data_param = opt::BuildIntValueParameterNode(func_graph, 0, "input_data");
  ASSERT_NE(data_param, nullptr);
  auto data_param1 = opt::BuildIntValueParameterNode(func_graph, 1, "input_data1");
  ASSERT_NE(data_param1, nullptr);
  auto cnode = InitArgminFusionNodeWithInputNum3(func_graph, data_param, data_param1);
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), kNumInputNum2);
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameArgMinFusion);
  ASSERT_NE(mapper, nullptr);
  auto status = mapper->Mapper(cnode);
  ASSERT_EQ(status, lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), kNumInputNum2);
  auto cnode_input_1 = cnode->input(1);
  auto input_param = utils::isa<ParameterPtr>(cnode_input_1);
  ASSERT_EQ(input_param, true);
  auto cnode_input_0 = cnode->input(0);
  auto input_value_node = utils::isa<ValueNodePtr>(cnode_input_0);
  ASSERT_EQ(input_value_node, true);
  auto is_true = opt::CheckPrimitiveType(cnode, prim::kPrimArgMin);
  ASSERT_EQ(is_true, true);
  auto value_node = cnode->input(0)->cast<ValueNodePtr>();
  auto new_prim = GetValueNode<PrimitivePtr>(value_node);
  auto attr_size = new_prim->attrs().size();
  ASSERT_EQ(attr_size, 2);
  MS_LOG(INFO) << "PASS";
}
}  // namespace mindspore