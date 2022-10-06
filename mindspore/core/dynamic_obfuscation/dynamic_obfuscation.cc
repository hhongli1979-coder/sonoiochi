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

#include "dynamic_obfuscation.h"
#include "include/common/debug/anf_ir_dump.h"
#include "utils/info.h"
#include "ir/anf.h"
#include "ir/tensor.h"
#include "ops/core_ops.h"

namespace mindspore {
using Tensor = mindspore::tensor::Tensor;
using MetaTensor = mindspore::tensor::MetaTensor;
using CSRTensor = mindspore::tensor::CSRTensor;
using COOTensor = mindspore::tensor::COOTensor;
using TensorOrderMap = std::map<std::string, std::shared_ptr<Tensor>>;
using mindspore::abstract::AbstractTensor;
using mindspore::abstract::AbstractTensorPtr;
using mindspore::abstract::AbstractTuple;
using mindspore::abstract::AbstractTuplePtr;

constexpr float weak_obf_thr = 0.05;
constexpr float moderate_obf_thr = 0.1;
constexpr float strong_obf_thr = 0.2;

constexpr int expand_rate = 10;  // total node need for a switch graph

ShapeVector get_node_shape(AnfNodePtr input_node) {
  if (input_node == nullptr) {
    MS_LOG(ERROR) << "Input_node is nullptr, get shape failed!";
    return {};
  }
  AbstractBasePtr input_abstract = input_node->abstract();
  if (input_abstract == nullptr) {
    MS_LOG(ERROR) << "The abstract of input_node is nullptr, get shape failed!";
    return {};
  }
  AbstractTensorPtr input_abstract_tensor = input_abstract->cast<mindspore::abstract::AbstractTensorPtr>();
  mindspore::abstract::ShapePtr shape_ptr = input_abstract_tensor->shape();
  return shape_ptr->shape();
}

TypeId get_node_dtype(AnfNodePtr input_node) {
  if (input_node == nullptr) {
    MS_LOG(ERROR) << "Input_node is nullptr, get dtype failed!";
    return {};
  }
  AbstractBasePtr input_abstract = input_node->abstract();

  if (input_abstract == nullptr) {
    MS_LOG(ERROR) << "The abstract of input_node is nullptr, get dtype failed!";
    return {};
  }
  AbstractTensorPtr input_abstract_tensor = input_abstract->cast<mindspore::abstract::AbstractTensorPtr>();
  AbstractBasePtr node_element = input_abstract_tensor->element();
  mindspore::abstract::AbstractScalarPtr node_element_abs =
    node_element->cast<mindspore::abstract::AbstractScalarPtr>();

  TypeId data_type = node_element_abs->BuildType()->type_id();
  return data_type;
}

std::vector<string> name_split(const string &node_name, const string &split_sign) {
  char *strc = new char[strlen(node_name.c_str()) + 1];
  strcpy(strc, node_name.c_str());
  std::vector<string> res;
  char *temp = strtok(strc, split_sign.c_str());
  while (temp != NULL) {
    res.push_back(string(temp));
    temp = strtok(NULL, split_sign.c_str());
  }
  delete[] strc;
  return res;
}

ValueNodePtr build_tuple_value_node(std::vector<int64_t> values) {
  mindspore::ValueNodePtr v_node = std::make_shared<mindspore::ValueNode>(MakeValue(values));
  AbstractBasePtrList abs_list;
  for (int64 item : values) {
    abs_list.emplace_back(std::make_shared<mindspore::abstract::AbstractScalar>(int64_t(item)));
  }
  auto abs_tuple = std::make_shared<mindspore::abstract::AbstractTuple>(abs_list);
  v_node->set_abstract(abs_tuple);
  return v_node;
}

// FuncGraphPtr build_node_graph(CNodePtr node) {
//  mindspore::FuncGraphPtr new_graph = std::make_shared<FuncGraph>();
//  mindspore::ParameterPtr graph_input = new_graph->add_parameter();
//  graph_input->set_name("graph_input");
//  auto node_inputs = node->inputs();
//  ValueNodePtr node_value = node_inputs[0];
//}

FuncGraphPtr DynamicObfuscator::ObfuscateMindIR(const FuncGraphPtr &func_graph) {
  using namespace std;
//  MindIRLoader mindir_loader(false, reinterpret_cast<unsigned char *>(dec_key_), key_len_, dec_mode_, false);
//  FuncGraphPtr func_graph = mindir_loader.LoadMindIR(file_name);
  DumpIR("/dump_path/input_net_dump.ir", func_graph);

  MS_LOG(INFO) << "start obfuscation!";
  auto mgr = Manage(func_graph);
  auto all_nodes = mgr->all_nodes();
  int node_nums = all_nodes.size();
  MS_LOG(INFO) << "Total node num: " << node_nums;

  // do op-wise fake-branch obfuscation
  (void)op_wise_fake_branch(func_graph);

  //  (void) flatten_graph(func_graph);

  DumpIR("/dump_path/obfuscate_net.ir", func_graph);
  return func_graph;
}

void DynamicObfuscator::flatten_graph(FuncGraphPtr func_graph) {
  auto mgr = Manage(func_graph);
  auto all_nodes = mgr->all_nodes();
  std::vector<CNodePtr> flatten_nodes;
  std::vector<FuncGraphPtr> branch_graphs;
  for (size_t i = 0; i < flatten_nodes.size(); i++) {
    CNodePtr node_i = flatten_nodes[i];
    branch_graphs.push_back(nullptr);
  }
}

void DynamicObfuscator::op_wise_fake_branch(FuncGraphPtr func_graph) {
  auto mgr = Manage(func_graph);
  auto all_nodes = mgr->all_nodes();
  int obfuscate_target_num = std::ceil(all_nodes.size() * obf_ratio_ / expand_rate);
  int obfuscate_node_num = 0;
  for (AnfNodePtr node : all_nodes) {
    std::string obf_type = single_op_obfuscate_type(node);
    MS_LOG(WARNING) << "obf_type: " << obf_type;
    if (obf_type == "MatMul-op") {
      obfuscate_node_num += 1;
      MS_LOG(WARNING) << "Find a MatMul Node: " << node->fullname_with_scope();
      std::vector<AnfNodePtr> node_inputs = node->cast<mindspore::CNodePtr>()->inputs();
      mindspore::AnfNodePtr input_1 = node_inputs[1];
      CNodePtr equal_c_node = get_flag_node(func_graph, input_1);  // would be replaced by self_defined ops
      (void)replace_matmul_node(node->cast<CNodePtr>(), func_graph, equal_c_node);
      MS_LOG(WARNING) << "finished one replace. " << node->fullname_with_scope();
    }
    if (obfuscate_node_num >= obfuscate_target_num) {
      break;
    }
  }
}

std::string DynamicObfuscator::single_op_obfuscate_type(AnfNodePtr node) {
  if (node->isa<CNode>()) {
    std::string node_name = node->fullname_with_scope();
    MS_LOG(WARNING) << "node_name: " << node_name;
    std::vector<string> split_words = name_split(node_name, "/");
    std::string op_name = split_words[split_words.size() - 1];
    for (std::string target_op_name : obf_target_op) {
      if (op_name.find(target_op_name) == 0) {
        return target_op_name;
      }
    }
    return "";
  }
  return "";
}

CNodePtr DynamicObfuscator::get_flag_node(FuncGraphPtr func_graph, AnfNodePtr prev_node) {
  // construct password tensor
  ShapeVector y_shape{1, 1};
  tensor::TensorPtr password_tensor = std::make_shared<Tensor>(mindspore::kNumberTypeInt32, y_shape);  // change dtype
  int *tensor_data = reinterpret_cast<int *>(password_tensor->data_c());
  for (int i = 0; i < password_tensor->data().size(); i++) {
    tensor_data[i] = obf_password_;
  }
  mindspore::ValueNodePtr password_tensor_node = std::make_shared<mindspore::ValueNode>(password_tensor);
  password_tensor_node->set_abstract(password_tensor->ToAbstract());
  (void)func_graph->AddValueNode(password_tensor_node);

  if (obf_password_ != 0) {
    MS_LOG(WARNING) << "debug password mode.";
    if (!has_build_appended_input) {
      MS_LOG(WARNING) << "debug build parameter y .";
      auto y = func_graph->add_parameter();
      y->set_name("y");
      tensor::TensorPtr y_tensor = std::make_shared<Tensor>(mindspore::kNumberTypeInt32, y_shape);
      y->set_abstract(y_tensor->ToAbstract());
      has_build_appended_input = true;
    }
    auto y = func_graph->GetParameterByName("y");
    // add equal function
    auto equal_v_node = std::make_shared<mindspore::ValueNode>(mindspore::prim::kPrimEqual);
    (void)func_graph->AddValueNode(equal_v_node);
    auto equal_c_node = func_graph->NewCNode({equal_v_node, y, password_tensor_node});
    auto equal_tensor = std::make_shared<Tensor>(mindspore::kNumberTypeBool, y_shape);
    equal_c_node->set_abstract(equal_tensor->ToAbstract());
    (void)func_graph->AddNode(equal_c_node);
    MS_LOG(INFO) << "construct y==1 finished!";
    return equal_c_node;
  }

  // test stride_slice operation
  mindspore::PrimitivePtr reshape_prim = mindspore::prim::kPrimReshape;
  reshape_prim->set_attr("is_load", MakeValue(true));
  mindspore::ValueNodePtr reshape_v_node = std::make_shared<mindspore::ValueNode>(reshape_prim);
  (void)func_graph->AddValueNode(reshape_v_node);
  ShapeVector prev_node_shape = get_node_shape(prev_node);
  int shape_multiply = 1;
  for (int shape_i: prev_node_shape) {
    shape_multiply *= shape_i;
  }
  MS_LOG(WARNING) << "[debug] shape_multiply: " << shape_multiply;

  ShapeVector flat_shape{1, shape_multiply};
  mindspore::CNodePtr reshape_c_node = func_graph->NewCNode({reshape_v_node, prev_node});
  //  TypeId data_type = get_node_dtype(input_1);
  auto abs = std::make_shared<abstract::AbstractTensor>(kFloat32, flat_shape);
  reshape_c_node->set_abstract(abs);
  (void)func_graph->AddNode(reshape_c_node);

  // the first stride_slice x[0]
  ShapeVector begin_1{0, 0};
  ShapeVector stride_1{1, 1};
  mindspore::ValueNodePtr begin_1_v_node = build_tuple_value_node(begin_1);
  mindspore::ValueNodePtr stride_1_v_node = build_tuple_value_node(stride_1);
  mindspore::ValueNodePtr end_1_v_node = build_tuple_value_node(flat_shape);
  (void)func_graph->AddValueNode(begin_1_v_node);
  (void)func_graph->AddValueNode(stride_1_v_node);
  (void)func_graph->AddValueNode(end_1_v_node);
  mindspore::PrimitivePtr slice_prim_1 = mindspore::prim::kPrimStridedSlice;
  slice_prim_1->set_attr("is_load", MakeValue(true));
  slice_prim_1->set_attr("new_axis_mask", MakeValue(int64_t(0)));
  slice_prim_1->set_attr("shrink_axis_mask", MakeValue(int64_t(1)));
  slice_prim_1->set_attr("end_mask", MakeValue(int64_t(2)));
  slice_prim_1->set_attr("begin_mask", MakeValue(int64_t(2)));
  slice_prim_1->set_attr("ellipsis_mask", MakeValue(int64_t(0)));
  mindspore::ValueNodePtr slice_v_node_1 = std::make_shared<mindspore::ValueNode>(slice_prim_1);
  mindspore::CNodePtr slice_c_node_1 =
    func_graph->NewCNode({slice_v_node_1, reshape_c_node, begin_1_v_node, end_1_v_node, stride_1_v_node});
  ShapeVector slice_1_shape{shape_multiply};
  slice_c_node_1->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, slice_1_shape));
  (void)func_graph->AddValueNode(slice_v_node_1);
  (void)func_graph->AddNode(slice_c_node_1);

  // the first stride_slice x[0][0]
  ShapeVector begin_2{0};
  ShapeVector end_2{1};
  ShapeVector stride_2{1};
  mindspore::ValueNodePtr begin_2_v_node = build_tuple_value_node(begin_2);
  mindspore::ValueNodePtr end_2_v_node = build_tuple_value_node(end_2);
  mindspore::ValueNodePtr stride_2_v_node = build_tuple_value_node(stride_2);
  (void)func_graph->AddValueNode(begin_2_v_node);
  (void)func_graph->AddValueNode(stride_2_v_node);
  (void)func_graph->AddValueNode(end_2_v_node);
  mindspore::PrimitivePtr slice_prim_2 = mindspore::prim::kPrimStridedSlice;
  slice_prim_2->set_attr("is_load", MakeValue(true));
  slice_prim_2->set_attr("new_axis_mask", MakeValue(int64_t(0)));
  slice_prim_2->set_attr("shrink_axis_mask", MakeValue(int64_t(1)));
  slice_prim_2->set_attr("end_mask", MakeValue(int64_t(0)));
  slice_prim_2->set_attr("begin_mask", MakeValue(int64_t(0)));
  slice_prim_2->set_attr("ellipsis_mask", MakeValue(int64_t(0)));
  mindspore::ValueNodePtr slice_v_node_2 = std::make_shared<mindspore::ValueNode>(slice_prim_2);
  mindspore::CNodePtr slice_c_node_2 =
    func_graph->NewCNode({slice_v_node_2, slice_c_node_1, begin_2_v_node, end_2_v_node, stride_2_v_node});
  ShapeVector slice_2_shape{1};
  slice_c_node_2->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, slice_2_shape));
  (void)func_graph->AddValueNode(slice_v_node_2);
  (void)func_graph->AddNode(slice_c_node_2);

  // the second stride_slice x[0][1]
  ShapeVector begin_3{1};
  ShapeVector end_3{1};
  ShapeVector stride_3{2};
  mindspore::ValueNodePtr begin_3_v_node = build_tuple_value_node(begin_3);
  mindspore::ValueNodePtr end_3_v_node = build_tuple_value_node(end_3);
  mindspore::ValueNodePtr stride_3_v_node = build_tuple_value_node(stride_3);
  (void)func_graph->AddValueNode(begin_3_v_node);
  (void)func_graph->AddValueNode(stride_3_v_node);
  (void)func_graph->AddValueNode(end_3_v_node);
  mindspore::PrimitivePtr slice_prim_3 = mindspore::prim::kPrimStridedSlice;
  slice_prim_3->set_attr("is_load", MakeValue(true));
  slice_prim_3->set_attr("new_axis_mask", MakeValue(int64_t(0)));
  slice_prim_3->set_attr("shrink_axis_mask", MakeValue(int64_t(1)));
  slice_prim_3->set_attr("end_mask", MakeValue(int64_t(0)));
  slice_prim_3->set_attr("begin_mask", MakeValue(int64_t(0)));
  slice_prim_3->set_attr("ellipsis_mask", MakeValue(int64_t(0)));
  mindspore::ValueNodePtr slice_v_node_3 = std::make_shared<mindspore::ValueNode>(slice_prim_3);
  mindspore::CNodePtr slice_c_node_3 =
          func_graph->NewCNode({slice_v_node_3, slice_c_node_1, begin_3_v_node, end_3_v_node, stride_3_v_node});
  ShapeVector slice_3_shape{1};
  slice_c_node_3->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, slice_3_shape));
  (void)func_graph->AddValueNode(slice_v_node_3);
  (void)func_graph->AddNode(slice_c_node_3);

  // add opaque predicate
  PrimitivePtr custom_prim = mindspore::prim::kPrimOpaquePredicate;

  custom_prim->set_attr("is_load", MakeValue(true));
  std::vector<ValuePtr> input_names_value;
  input_names_value.push_back(std::make_shared<StringImm>("x"));
  input_names_value.push_back(std::make_shared<StringImm>("y"));
  custom_prim->set_attr("input_names", std::make_shared<ValueList>(input_names_value));
  std::vector<ValuePtr> output_names_value;
  output_names_value.push_back(std::make_shared<StringImm>("output"));
  custom_prim->set_attr("output_names", std::make_shared<ValueList>(output_names_value));
  //  custom_prim->set_prim_type(kPrimTypeUserCustom);
  auto opaque_v_node = std::make_shared<mindspore::ValueNode>(custom_prim);
  (void)func_graph->AddValueNode(opaque_v_node);
  auto opaque_c_node = func_graph->NewCNode({opaque_v_node, slice_c_node_2, slice_c_node_3});
  auto bool_tensor = std::make_shared<Tensor>(mindspore::kNumberTypeBool, y_shape);
  opaque_c_node->set_abstract(bool_tensor->ToAbstract());
  (void)func_graph->AddNode(opaque_c_node);
  return opaque_c_node;
}

void DynamicObfuscator::replace_matmul_node(CNodePtr node, FuncGraphPtr func_graph, CNodePtr flag_node) {
  std::vector<AnfNodePtr> node_inputs = node->cast<mindspore::CNodePtr>()->inputs();
  mindspore::ValueNodePtr matmul_v_node = node_inputs[0]->cast<mindspore::ValueNodePtr>();
  mindspore::AnfNodePtr input_1 = node_inputs[1];
  mindspore::AnfNodePtr input_2 = node_inputs[2];

  // construct branch 1
  mindspore::FuncGraphPtr fg_1 = std::make_shared<FuncGraph>();

  // input_x
  ParameterPtr branch_1_input_x = fg_1->add_parameter();
  branch_1_input_x->set_abstract(input_1->abstract());
  branch_1_input_x->set_name("branch_1_input_x");

  // input_y
  ParameterPtr branch_1_input_y = fg_1->add_parameter();
  branch_1_input_y->set_abstract(input_2->abstract());
  branch_1_input_y->set_name("branch_1_input_y");

  mindspore::CNodePtr matmul_c_node_1 = fg_1->NewCNode({matmul_v_node, branch_1_input_x, branch_1_input_y});
  matmul_c_node_1->set_abstract(node->cast<mindspore::CNodePtr>()->abstract());
  (void)fg_1->AddNode(matmul_c_node_1);

  // add return node
  mindspore::ValueNodePtr return_v_node_1 = std::make_shared<mindspore::ValueNode>(mindspore::prim::kPrimReturn);
  (void)fg_1->AddValueNode(return_v_node_1);
  mindspore::CNodePtr branch_1_return = fg_1->NewCNode({return_v_node_1, matmul_c_node_1});
  (void)fg_1->AddNode(branch_1_return);
  fg_1->set_return(branch_1_return);
  fg_1->set_flag(FUNC_GRAPH_FLAG_DEFER_INLINE, true);

  mindspore::ValueNodePtr partial_v_node_1 = std::make_shared<mindspore::ValueNode>(mindspore::prim::kPrimPartial);
  (void)func_graph->AddValueNode(partial_v_node_1);
  mindspore::ValueNodePtr fg_1_node = std::make_shared<mindspore::ValueNode>(fg_1);
  fg_1_node->set_abstract(fg_1->ToAbstract());
  (void)func_graph->AddValueNode(fg_1_node);
  mindspore::CNodePtr partial_c_node_1 = func_graph->NewCNode({partial_v_node_1, fg_1_node, input_1, input_2});
  //  partial_c_node_1->set_abstract(std::make_shared<mindspore::FuncGraph>()->ToAbstract());
  (void)func_graph->AddNode(partial_c_node_1);

  // construct branch 2
  mindspore::FuncGraphPtr fg_2 = std::make_shared<FuncGraph>();
  // add input_x
  ParameterPtr branch_2_input_x = fg_2->add_parameter();
  branch_2_input_x->set_abstract(input_1->abstract());
  branch_2_input_x->set_name("branch_2_input_x");
  // add input_y
  ParameterPtr branch_2_input_y = fg_2->add_parameter();
  branch_2_input_y->set_abstract(input_2->abstract());
  branch_2_input_y->set_name("branch_2_input_y");

  // add matmul CNode
  mindspore::CNodePtr matmul_c_node_2 = fg_2->NewCNode({matmul_v_node, branch_2_input_x, branch_2_input_y});
  matmul_c_node_2->set_abstract(node->cast<mindspore::CNodePtr>()->abstract());
  (void)fg_2->AddNode(matmul_c_node_2);

  // add return node
  mindspore::ValueNodePtr return_v_node_2 = std::make_shared<mindspore::ValueNode>(mindspore::prim::kPrimReturn);
  (void)fg_2->AddValueNode(return_v_node_2);
  mindspore::CNodePtr branch_2_return = fg_2->NewCNode({return_v_node_2, matmul_c_node_2});
  (void)fg_2->AddNode(branch_2_return);
  fg_2->set_return(branch_2_return);
  fg_2->set_flag(FUNC_GRAPH_FLAG_DEFER_INLINE, true);

  // add partial for branch_2
  ShapeVector matmul_2_shape = get_node_shape(input_2);
  TypeId type_id = get_node_dtype(input_2);
  tensor::TensorPtr matmul_2_weight = std::make_shared<Tensor>(type_id, matmul_2_shape);
  mindspore::ValueNodePtr matmul_weight_v_node = std::make_shared<mindspore::ValueNode>(matmul_2_weight);
  matmul_weight_v_node->set_abstract(matmul_2_weight->ToAbstract());
  (void)func_graph->AddValueNode(matmul_weight_v_node);

  mindspore::ValueNodePtr partial_v_node_2 = std::make_shared<mindspore::ValueNode>(mindspore::prim::kPrimPartial);
  (void)func_graph->AddValueNode(partial_v_node_2);
  mindspore::ValueNodePtr fg_2_node = std::make_shared<mindspore::ValueNode>(fg_2);
  fg_2_node->set_abstract(fg_2->ToAbstract());
  (void)func_graph->AddValueNode(fg_2_node);
  mindspore::CNodePtr partial_c_node_2 =
    func_graph->NewCNode({partial_v_node_2, fg_2_node, input_1, matmul_weight_v_node});
  (void)func_graph->AddNode(partial_c_node_2);

  // add switch node
  mindspore::ValueNodePtr switch_v_node = std::make_shared<mindspore::ValueNode>(mindspore::prim::kPrimSwitch);
  (void)func_graph->AddValueNode(switch_v_node);
  mindspore::CNodePtr switch_c_node =
    func_graph->NewCNode({switch_v_node, flag_node, partial_c_node_1, partial_c_node_2});
  func_graph->AddNode(switch_c_node);

  // add call node
  mindspore::CNodePtr call_cnode = func_graph->NewCNode({switch_c_node});
  func_graph->AddNode(call_cnode);
  // add fg_1 and fg_2 to func_graph
  auto mgr = mindspore::Manage(func_graph);
  mgr->AddFuncGraph(fg_1);
  mgr->AddFuncGraph(fg_2);
  mgr->Replace(node, call_cnode);
}

}  // namespace mindspore
