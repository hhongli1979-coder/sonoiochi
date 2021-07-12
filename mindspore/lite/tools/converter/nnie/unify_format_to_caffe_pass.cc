/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "unify_format_to_caffe_pass.h"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include "ops/batch_norm.h"
#include "ops/batch_to_space.h"
#include "ops/bias_add.h"
#include "ops/depth_to_space.h"
#include "ops/fused_batch_norm.h"
#include "ops/fusion/activation.h"
#include "ops/fusion/avg_pool_fusion.h"
#include "ops/fusion/conv2d_fusion.h"
#include "ops/fusion/conv2d_transpose_fusion.h"
#include "ops/fusion/max_pool_fusion.h"
#include "ops/fusion/prelu_fusion.h"
#include "ops/fusion/topk_fusion.h"
#include "ops/instance_norm.h"
#include "ops/lrn.h"
#include "ops/resize.h"
#include "ops/roi_pooling.h"
#include "ops/space_to_batch.h"
#include "ops/space_to_batch_nd.h"
#include "ops/space_to_depth.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kFormatChanged = "format_change";
constexpr size_t SHAPE_SIZE = 4;
const std::vector<int> NH2NC = {0, 3, 1, 2};
const std::vector<int> NC2NH = {0, 2, 3, 1};

const std::unordered_map<std::string, std::vector<size_t>> NCHWOpMap = {{ops::kNameActivation, {1}},
                                                                        {ops::kNameAvgPoolFusion, {1}},
                                                                        {ops::kNameBatchNorm, {1}},
                                                                        {ops::kNameBatchToSpace, {1}},
                                                                        {ops::kNameBiasAdd, {1}},
                                                                        {ops::kNameConv2DFusion, {1}},
                                                                        {ops::kNameConv2dTransposeFusion, {1}},
                                                                        {ops::kNameDepthToSpace, {1}},
                                                                        {ops::kNameFusedBatchNorm, {1}},
                                                                        {ops::kNameLRN, {1}},
                                                                        {ops::kNameMaxPoolFusion, {1}},
                                                                        {ops::kNamePReLUFusion, {1}},
                                                                        {ops::kNameResize, {1}},
                                                                        {ops::kNameROIPooling, {1}},
                                                                        {ops::kNameSpaceToBatch, {1}},
                                                                        {ops::kNameSpaceToBatchND, {1}},
                                                                        {ops::kNameSpaceToDepth, {1}},
                                                                        {ops::kNameTopKFusion, {1}}};

const std::unordered_set<std::string> NCHWOpSet = {ops::kNameActivation,
                                                   ops::kNameAvgPoolFusion,
                                                   ops::kNameBatchNorm,
                                                   ops::kNameBatchToSpace,
                                                   ops::kNameBiasAdd,
                                                   ops::kNameConv2DFusion,
                                                   ops::kNameConv2dTransposeFusion,
                                                   ops::kNameDepthToSpace,
                                                   ops::kNameFusedBatchNorm,
                                                   ops::kNameInstanceNorm,
                                                   ops::kNameLRN,
                                                   ops::kNameMaxPoolFusion,
                                                   ops::kNamePReLUFusion,
                                                   ops::kNameResize,
                                                   ops::kNameROIPooling,
                                                   ops::kNameSpaceToBatch,
                                                   ops::kNameSpaceToBatchND,
                                                   ops::kNameSpaceToDepth,
                                                   ops::kNameTopKFusion};

bool IsSpecialType(const CNodePtr &cnode) {
  if (nnie::CheckPrimitiveType(cnode, prim::kPrimTupleGetItem) || nnie::CheckPrimitiveType(cnode, prim::kPrimDepend) ||
      nnie::CheckPrimitiveType(cnode, prim::kPrimMakeTuple) || nnie::CheckPrimitiveType(cnode, prim::kPrimReturn)) {
    return true;
  }
  return false;
}

mindspore::Format __attribute__((unused)) GetCNodeFormat(const CNodePtr &cnode, nnie::FmkType fmk_type) {
  MS_ASSERT(cnode != nullptr);
  auto prim_node = cnode->input(0);
  auto prim = GetValueNode<PrimitivePtr>(prim_node);
  MS_ASSERT(prim != nullptr);
  if (fmk_type == nnie::FmkType_TFLITE) {
    return mindspore::NHWC;
  } else if (fmk_type == nnie::FmkType_TF) {
    if (prim->GetAttr(ops::kFormat) != nullptr) {
      return static_cast<Format>(GetValue<int64_t>(prim->GetAttr(ops::kFormat)));
    }
    return mindspore::NHWC;
  } else if (fmk_type == nnie::FmkType_ONNX) {
    if (prim->GetAttr(ops::kFormat) != nullptr && GetValue<int64_t>(prim->GetAttr(ops::kFormat)) == NHWC) {
      return mindspore::NHWC;
    }
    return mindspore::NCHW;
  }
  return mindspore::NCHW;
}

STATUS FetchShapeFromAbstract(const CNodePtr &cnode, int index, std::vector<int64_t> *shape_vec, bool is_input) {
  MS_ASSERT(cnode != nullptr && shape_vec != nullptr);
  auto abstract = cnode->abstract();
  if (is_input) {
    abstract = nnie::GetCNodeInputAbstract(cnode, index);
  }
  if (utils::isa<abstract::AbstractList>(abstract)) {
    MS_LOG(ERROR) << "don't support now.";
    return lite::RET_NOT_SUPPORT;
  }
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "abstract is nullptr.";
    return lite::RET_ERROR;
  }
  if (!utils::isa<abstract::AbstractTensorPtr>(abstract)) {
    MS_LOG(ERROR) << "abstract should be anstract tensor.";
    return lite::RET_ERROR;
  }
  auto abstract_tensor = abstract->cast<abstract::AbstractTensorPtr>();
  if (!utils::isa<abstract::ShapePtr>(abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "shape of Abstract should be ShapePtr.";
    return lite::RET_ERROR;
  }
  *shape_vec = utils::cast<abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
  return lite::RET_OK;
}
}  // namespace

STATUS UnifyFormatToCaffe::TransTransFusion(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (!nnie::CheckPrimitiveType(cnode, prim::kPrimTranspose) ||
        !nnie::CheckPrimitiveType(cnode->input(1), prim::kPrimTranspose)) {
      continue;
    }
    std::vector<int> post_perm;
    if (nnie::GetTransposePerm(cnode, &post_perm) != lite::RET_OK) {
      MS_LOG(DEBUG) << "tanspose perm cannot be obtained.";
      continue;
    }
    std::vector<int> pre_perm;
    auto pre_node = cnode->input(1);
    auto pre_cnode = pre_node->cast<CNodePtr>();
    if (pre_cnode == nullptr) {
      return false;
    }
    if (nnie::GetTransposePerm(pre_cnode, &pre_perm) != lite::RET_OK) {
      MS_LOG(DEBUG) << "tanspose perm cannot be obtained.";
      continue;
    }
    if ((pre_perm == NH2NC && post_perm == NC2NH) || (pre_perm == NC2NH && post_perm == NH2NC)) {
      func_graph->manager()->Replace(cnode, pre_cnode->input(1));
    }
  }
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::InsertPreTranspose(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t index,
                                              bool depend) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  if (index >= cnode->size()) {
    MS_LOG(ERROR) << "index out of range.";
    return lite::RET_ERROR;
  }
  ShapeVector shape_vec;
  if (FetchShapeFromAbstract(cnode, index, &shape_vec, true) != lite::RET_OK) {
    MS_LOG(ERROR) << "fetch input shape failed.";
    return lite::RET_ERROR;
  }
  if (shape_vec.size() != SHAPE_SIZE) {
    return lite::RET_NO_CHANGE;
  }
  std::vector<int> perm = depend ? NH2NC : NC2NH;
  auto trans_cnode = nnie::GenTransposeNode(func_graph, cnode->input(index), perm,
                                            cnode->fullname_with_scope() + "_" + std::to_string(index) + "_pre");
  if (trans_cnode == nullptr) {
    MS_LOG(ERROR) << "generaa transpose node failed.";
    return lite::RET_ERROR;
  }
  auto trans_abstarct = nnie::GetCNodeInputAbstract(cnode, index)->Clone();
  ShapeVector trans_output_shape = depend ? ShapeVector{shape_vec[0], shape_vec[3], shape_vec[1], shape_vec[2]}
                                          : ShapeVector{shape_vec[0], shape_vec[2], shape_vec[3], shape_vec[1]};
  trans_abstarct->set_shape(std::make_shared<abstract::Shape>(trans_output_shape));
  trans_cnode->set_abstract(trans_abstarct);
  auto prim = GetValueNode<PrimitivePtr>(trans_cnode->input(0));
  MS_ASSERT(prim != nullptr);
  auto manager = func_graph->manager();
  MS_ASSERT(manager != nullptr);
  auto tr = manager->Transact();
  tr.SetEdge(cnode, index, trans_cnode);
  tr.Commit();
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::HandleDependFormatNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  bool need_insert_trans = true;
  auto graph_inputs = func_graph->get_inputs();
  if (utils::isa<CNode>(cnode->input(1))) {
    auto input_cnode = cnode->input(1)->cast<CNodePtr>();
    if (nnie::CheckPrimitiveType(input_cnode, prim::kPrimTupleGetItem)) {
      input_cnode = input_cnode->input(1)->cast<CNodePtr>();
      MS_ASSERT(input_cnode != nullptr);
    }
    auto input_prim = GetValueNode<PrimitivePtr>(input_cnode->input(0));
    MS_ASSERT(input_prim != nullptr);
    if (input_prim->GetAttr(kFormatChanged) != nullptr && GetValue<bool>(input_prim->GetAttr(kFormatChanged))) {
      need_insert_trans = false;
    }
  } else if (std::find(graph_inputs.begin(), graph_inputs.end(), cnode->input(1)) == graph_inputs.end()) {
    MS_LOG(ERROR) << "input node don't support now.";
    return lite::RET_NOT_SUPPORT;
  }
  if (need_insert_trans) {
    auto status = InsertPreTranspose(func_graph, cnode, 1, true);
    if (status == lite::RET_NO_CHANGE) {
      return lite::RET_OK;
    }
    if (status != lite::RET_OK) {
      MS_LOG(ERROR) << "insert pre transpose failed.";
      return lite::RET_ERROR;
    }
  }
  ShapeVector shape_vec;
  if (FetchShapeFromAbstract(cnode, 0, &shape_vec, false) != lite::RET_OK) {
    MS_LOG(ERROR) << "fetch output shape failed.";
    return lite::RET_ERROR;
  }
  if (shape_vec.size() != SHAPE_SIZE) {
    MS_LOG(DEBUG) << "output shape don't need to adjust.";
    return lite::RET_OK;
  }
  ShapeVector cnode_output_shape = {shape_vec[0], shape_vec[3], shape_vec[1], shape_vec[2]};
  cnode->abstract()->set_shape(std::make_shared<abstract::Shape>(cnode_output_shape));
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_ASSERT(prim != nullptr);
  prim->AddAttr(kFormatChanged, MakeValue<bool>(true));
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::HandleDisdependFormatNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  for (size_t i = 1; i < cnode->size(); ++i) {
    if (utils::isa<CNode>(cnode->input(i))) {
      auto input_cnode = cnode->input(i)->cast<CNodePtr>();
      if (nnie::CheckPrimitiveType(input_cnode, prim::kPrimTupleGetItem)) {
        input_cnode = input_cnode->input(1)->cast<CNodePtr>();
        MS_ASSERT(input_cnode != nullptr);
      }
      auto input_prim = GetValueNode<PrimitivePtr>(input_cnode->input(0));
      MS_ASSERT(input_prim != nullptr);
      if (input_prim->GetAttr(kFormatChanged) == nullptr || !GetValue<bool>(input_prim->GetAttr(kFormatChanged))) {
        continue;
      }
      auto status = InsertPreTranspose(func_graph, cnode, i, false);
      if (status == lite::RET_NO_CHANGE) {
        continue;
      }
      if (status != lite::RET_OK) {
        MS_LOG(ERROR) << "insert pre transpose failed.";
        return lite::RET_ERROR;
      }
    }
  }
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::HandleGraphNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  if (IsSpecialType(cnode)) {
    return lite::RET_OK;
  }
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_ASSERT(prim != nullptr);
  STATUS status;
  if (NCHWOpSet.find(prim->name()) != NCHWOpSet.end()) {
    status = HandleDependFormatNode(func_graph, cnode);
  } else {
    status = HandleDisdependFormatNode(func_graph, cnode);
  }
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "handle node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::HandleResetShapeChangedNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  for (size_t i = 1; i < cnode->size(); ++i) {
    if (utils::isa<CNode>(cnode->input(i))) {
      auto input_cnode = cnode->input(i)->cast<CNodePtr>();
      if (nnie::CheckPrimitiveType(input_cnode, prim::kPrimTupleGetItem)) {
        input_cnode = input_cnode->input(1)->cast<CNodePtr>();
        MS_ASSERT(input_cnode != nullptr);
      }
      auto input_prim = GetValueNode<PrimitivePtr>(input_cnode->input(0));
      MS_ASSERT(input_prim != nullptr);
      if (input_prim->GetAttr(kFormatChanged) != nullptr && GetValue<bool>(input_prim->GetAttr(kFormatChanged))) {
        continue;
      }
      auto status = InsertPreTranspose(func_graph, cnode, i, false);
      if (status == lite::RET_NO_CHANGE) {
        continue;
      }
      if (status != lite::RET_OK) {
        MS_LOG(ERROR) << "insert pre transpose failed.";
        return lite::RET_ERROR;
      }
    }
  }
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::HandleResetShapebUnchangedNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  for (size_t i = 1; i < cnode->size(); ++i) {
    if (utils::isa<CNode>(cnode->input(i))) {
      auto input_cnode = cnode->input(i)->cast<CNodePtr>();
      if (nnie::CheckPrimitiveType(input_cnode, prim::kPrimTupleGetItem)) {
        input_cnode = input_cnode->input(1)->cast<CNodePtr>();
        MS_ASSERT(input_cnode != nullptr);
      }
      auto input_prim = GetValueNode<PrimitivePtr>(input_cnode->input(0));
      MS_ASSERT(input_prim != nullptr);
      if (input_prim->GetAttr(kFormatChanged) == nullptr || !GetValue<bool>(input_prim->GetAttr(kFormatChanged))) {
        continue;
      }
      auto status = InsertPreTranspose(func_graph, cnode, i, true);
      if (status == lite::RET_NO_CHANGE) {
        continue;
      }
      if (status != lite::RET_OK) {
        MS_LOG(ERROR) << "insert pre transpose failed.";
        return lite::RET_ERROR;
      }
    }
  }
  return lite::RET_OK;
}

STATUS UnifyFormatToCaffe::HandleResetGraphNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  if (IsSpecialType(cnode)) {
    return lite::RET_OK;
  }
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_ASSERT(prim != nullptr);
  STATUS status;
  if (prim->GetAttr(kFormatChanged) != nullptr && GetValue<bool>(prim->GetAttr(kFormatChanged))) {
    status = HandleResetShapeChangedNode(func_graph, cnode);
  } else {
    status = HandleResetShapebUnchangedNode(func_graph, cnode);
  }
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "reset node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

bool UnifyFormatToCaffe::RunReset(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  if (fmk_type_ != nnie::FmkType_TF && fmk_type_ != nnie::FmkType_TFLITE) {
    MS_LOG(DEBUG) << "graph has been meet";
    return true;
  }
  if (train_flag_) {
    MS_LOG(ERROR) << "train model don't support now.";
    return false;
  }
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (HandleResetGraphNode(func_graph, cnode) != lite::RET_OK) {
      MS_LOG(ERROR) << "reset func graph failed.";
      return false;
    }
  }
  if (TransTransFusion(func_graph) != lite::RET_OK) {
    MS_LOG(ERROR) << "transpose and transpose fusion failed.";
    return false;
  }
  return true;
}

bool UnifyFormatToCaffe::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  if (fmk_type_ != nnie::FmkType_TF && fmk_type_ != nnie::FmkType_TFLITE) {
    MS_LOG(DEBUG) << "graph has been meet";
    return true;
  }
  if (train_flag_) {
    MS_LOG(ERROR) << "train model don't support now.";
    return false;
  }
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (HandleGraphNode(func_graph, cnode) != lite::RET_OK) {
      MS_LOG(ERROR) << "handle graph node failed.";
      return false;
    }
  }
  if (TransTransFusion(func_graph) != lite::RET_OK) {
    MS_LOG(ERROR) << "transpose and transpose fusion failed.";
    return false;
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
