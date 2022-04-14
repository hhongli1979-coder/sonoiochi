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

#include "frontend/optimizer/batchnorm_transform.h"
#include "backend/common/optimizer/helper.h"
#include "pybind_api/pybind_patch.h"
#include "pybind_api/ir/tensor_py.h"
#include "pipeline/pynative/base.h"
#include "pipeline/jit/static_analysis/prim.h"
#include "include/common/utils/python_adapter.h"
#include "ir/func_graph.h"
#include "frontend/operator/ops.h"

#include <memory>
#include <utility>
#include <vector>

using std::vector;

namespace mindspore {
namespace opt {
namespace {
  const int64_t kBNDefaultInputNum = 6;
  const int64_t kOutputIndexZero = 0;
  const int64_t kOutputIndexOne = 1;
  const size_t kBNOutputNum = 3;
  const size_t kInputTensorNum = 2;
  const size_t kLoadInputNum = 3;
  const char kOpsFunctionModelName[] = "mindspore.ops.functional";
}

void CreateMultipleOutputsOfAnfNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, size_t output_num,
                                    std::vector<AnfNodePtr> *outputs) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(outputs);
  auto type_ptr = node->Type();
  auto shape_ptr = node->Shape();
  for (size_t i = 0; i < output_num; i++) {
    int64_t temp = SizeToLong(i);
    auto idx = NewValueNode(temp);
    MS_EXCEPTION_IF_NULL(idx);
    auto imm = std::make_shared<Int64Imm>(temp);
    auto abstract_scalar = std::make_shared<abstract::AbstractScalar>(imm);
    idx->set_abstract(abstract_scalar);
    auto tuple_getitem = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), node, idx});
    MS_EXCEPTION_IF_NULL(tuple_getitem);
    common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(type_ptr, i)},
                                                {common::AnfAlgo::GetOutputInferShape(node, shape_ptr, i)},
                                                tuple_getitem.get());
    (*outputs).push_back(tuple_getitem);
  }
}

AnfNodePtr CreateSubNode(const FuncGraphPtr &fg, const vector<AnfNodePtr> &inputs) {
  if (inputs.size() != kSubInputTensorNum) {
    return nullptr;
  }
  auto mean = inputs[0];
  auto tuple_getitems = inputs[1];
  static py::object sub_prim = python_adapter::GetPyFn(kOpsFunctionModelName, "sub");
  const auto &sub_adapter = py::cast<PrimitivePyAdapterPtr>(sub_prim);
  MS_EXCEPTION_IF_NULL(sub_adapter);
  auto prim_sub = sub_adapter->attached_primitive();
  if (prim_sub == nullptr) {
    prim_sub = std::make_shared<PrimitivePy>(sub_prim, sub_adapter);
    sub_adapter->set_attached_primitive(prim_sub);
  }
  auto sub_prim_node = NewValueNode(prim_sub);
  auto sub_node = fg->NewCNode({sub_prim_node, mean, tuple_getitems});
  return sub_node;
}
 
AnfNodePtr ProcessDataNode(const CNodePtr &node) {
  auto prim_bn = GetValueNode<PrimitivePtr>(node->input(0));
  auto momentum_val = prim_bn->GetAttr("momentum");
  if (momentum_val == nullptr) {
    return nullptr;
  }
  auto tensor_ptr = ScalarToTensor(momentum_val->cast<ScalarPtr>());
  auto data_node = NewValueNode(MakeValue(tensor_ptr));
  return data_node;
}
 
AnfNodePtr CreateMulNode(const FuncGraphPtr &fg, const vector<AnfNodePtr> &inputs) {
  if (inputs.size() != kMulInputTensorNum) {
    return nullptr;
  }
  auto data_node = inputs[0];
  auto sub_node = inputs[1];
  static py::object mul_prim = python_adapter::GetPyFn(kOpsFunctionModelName, "mul");
  const auto &mul_adapter = py::cast<PrimitivePyAdapterPtr>(mul_prim);
  MS_EXCEPTION_IF_NULL(mul_adapter);
  auto prim_mul = mul_adapter->attached_primitive();
  if (prim_mul == nullptr) {
    prim_mul = std::make_shared<PrimitivePy>(mul_prim, mul_adapter);
    mul_adapter->set_attached_primitive(prim_mul);
  }
  auto mul_prim_node = NewValueNode(prim_mul);
  auto mul_node = fg->NewCNode({mul_prim_node, data_node, sub_node});
  return mul_node;
}

AnfNodePtr TransformBatchNorm(const CNodePtr &node) {
  MS_LOG(INFO) << "Start to transform BatchNorm";
  auto fg = node->func_graph();
  if (fg == nullptr) {
    return nullptr;
  }
  auto mgr = fg->manager();
  if (mgr == nullptr) {
    return nullptr;
  }
  auto bn_inputs = node->inputs();
  if (bn_inputs.size() < kBNDefaultInputNum) {
    return nullptr;
  }
  // process bn
  auto load_moving_mean = bn_inputs[kIndex4];
  auto load_moving_var = bn_inputs[kIndex5];
  auto none1 = NewValueNode(std::make_shared<None>());
  auto none2 = NewValueNode(std::make_shared<None>());
  mgr->SetEdge(node, kIndex4, none1);
  mgr->SetEdge(node, kIndex5, none2);
  // create tuple_get_item node
vector<AnfNodePtr> tuple_getitems;
  (void)CreateMultipleOutputsOfAnfNode(fg, node, kBNOutputNum, &tuple_getitems);
  if (tuple_getitems.size() != kBNOutputNum) {
    MS_LOG(WARNING) << "kkkk output size dismatch";
    return nullptr;
  }
  // process sub node
  vector<AnfNodePtr> inputs{load_moving_mean, tuple_getitems[1]};
  auto mean_sub_node = CreateSubNode(fg, inputs);
  inputs = {load_moving_var, tuple_getitems[2]};
  auto var_sub_node = CreateSubNode(fg, inputs);
  if (mean_sub_node == nullptr || var_sub_node == nullptr) {
    return nullptr;
  }
  // process data node
  auto data_node = ProcessDataNode(node);
  // process mul node
  inputs = {data_node, mean_sub_node};
  auto mean_mul_node = CreateMulNode(fg, inputs);
  inputs = {data_node, var_sub_node};
  auto var_mul_node = CreateMulNode(fg, inputs);
  if (data_node == nullptr || mean_mul_node == nullptr || var_mul_node == nullptr) {
    return nullptr;
  }
  // get the input of load
  auto load_moving_mean_cnode = load_moving_mean->cast<CNodePtr>();
  auto load_moving_mean_inputs = load_moving_mean_cnode->inputs();
  auto load_moving_var_cnode = load_moving_var->cast<CNodePtr>();
  auto load_moving_var_inputs = load_moving_var_cnode->inputs();
  if (load_moving_mean_inputs.size() != kLoadInputNum || load_moving_var_inputs.size() != kLoadInputNum) {
    return nullptr;
  }
  // process assignsub node for moving mean
  // use the input of load rather than load as the input of side-effect op(AssignSub)
  auto moving_mean = load_moving_mean_inputs[kIndex1];
  auto u_monad = load_moving_mean_inputs[kIndex2];
  auto mean_assignsub_prim = NewValueNode(prim::kPrimAssignSub);
  auto mean_assignsub_node = fg->NewCNode({mean_assignsub_prim, moving_mean, mean_mul_node, u_monad});
  // process UpdateState1 for moving_mean
  auto mean_update_state_prim = NewValueNode(prim::kPrimUpdateState);
  auto mean_update_state_node = fg->NewCNode({mean_update_state_prim, u_monad, mean_assignsub_node});
  // process assignsub node for moving variance
  auto moving_var = load_moving_var_inputs[kIndex1];
  auto var_assignsub_prim = NewValueNode(prim::kPrimAssignSub);
  auto var_assignsub_node = fg->NewCNode({var_assignsub_prim, moving_var, var_mul_node, mean_update_state_node});
  // process UpdateState2 for moving_mean
  auto var_update_state_prim = NewValueNode(prim::kPrimUpdateState);
  auto var_update_state_node = fg->NewCNode({var_update_state_prim, mean_update_state_node, var_assignsub_node});
  if (mean_assignsub_node == nullptr || var_assignsub_node == nullptr ||
      mean_update_state_node == nullptr || var_update_state_node == nullptr) {
    return nullptr;
  }
  // process depend node
  auto depend_node = fg->output();
  if (!IsPrimitiveCNode(depend_node, prim::kPrimDepend)) {
    return nullptr;
  }
  auto depend_inputs = (depend_node->cast<CNodePtr>())->inputs();
  auto dependency = depend_inputs[2];
  // process maketuple
  auto make_tuple_prim = NewValueNode(prim::kPrimMakeTuple);
  auto make_tuple_node = fg->NewCNode({make_tuple_prim, dependency, var_update_state_node});
  mgr->SetEdge(depend_node, kIndex2, make_tuple_node);
  // auto mean_depend_prim = NewValueNode(prim::kPrimDepend);
  // auto mean_depend_node = fg->NewCNode({mean_depend_prim, fg_output, mean_assignsub_node});
  // auto var_depend_prim = NewValueNode(prim::kPrimDepend);
  // auto var_depend_node = fg->NewCNode({var_depend_prim, mean_depend_node, var_assignsub_node});
  // if (mean_depend_node == nullptr || var_depend_node == nullptr) {
  //   return nullptr;
  // }
  // // fg->set_output(var_depend_node);
  // return node;
  return make_tuple_node;
}

void BatchNormTransform(const FuncGraphPtr &root, const FuncGraphManagerPtr &manager) {
  // Transform only work in train process;
  auto env_ge = common::GetEnv("MS_GE_TRAIN");
  if (env_ge != "1") {
    return;
  }
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(root);
  AnfNodeSet all_node = manager->all_nodes();
  for (auto &node : all_node) {
    MS_EXCEPTION_IF_NULL(node);
    auto cnode = node->cast<CNodePtr>();
    AnfNodePtr new_node = nullptr;
    if (IsPrimitiveCNode(node, prim::kPrimBatchNorm)) {
      new_node = TransformBatchNorm(cnode);
      // This transformation has to be successful
      if (new_node == nullptr) {
        MS_LOG(EXCEPTION) << "BatchNorm transformation failed!";
      }
      MS_LOG(INFO) << "BatchNorm transform success.";
    }
    // if (new_node != nullptr) {
    //   auto users = manager->node_users()[node];
    //   for (auto &set_iter : users) {
    //     auto user_node = set_iter.first;
    //     auto index = set_iter.second;
    //     manager->SetEdge(user_node, index, new_node);
    //   }
    //   MS_LOG(INFO) << "transform success, new depend node:" << new_node->DebugString();
    // }
  }
}
}  // namespace opt
}  // namespace mindspore
