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

#include "tools/optimizer/graph/primitive_adjust_pass.h"
#include <map>
#include <memory>
#include <set>
#include <string>
#include "c_ops/abs.h"
#include "c_ops/batch_norm.h"
#include "c_ops/elu.h"
#include "c_ops/depthwise_conv2d.h"
#include "c_ops/fused_batch_norm.h"
#include "c_ops/fusion/activation.h"
#include "c_ops/fusion/add_fusion.h"
#include "c_ops/fusion/adder_fusion.h"
#include "c_ops/fusion/arg_max_fusion.h"
#include "c_ops/fusion/arg_min_fusion.h"
#include "c_ops/fusion/avg_pool_fusion.h"
#include "c_ops/fusion/conv2d_backprop_filter_fusion.h"
#include "c_ops/fusion/conv2d_backprop_input_fusion.h"
#include "c_ops/fusion/conv2d_fusion.h"
#include "c_ops/fusion/conv2d_transpose_fusion.h"
#include "c_ops/fusion/div_fusion.h"
#include "c_ops/fusion/exp_fusion.h"
#include "c_ops/fusion/l2_normalize_fusion.h"
#include "c_ops/fusion/layer_norm_fusion.h"
#include "c_ops/fusion/max_pool_fusion.h"
#include "c_ops/fusion/mul_fusion.h"
#include "c_ops/fusion/pad_fusion.h"
#include "c_ops/fusion/prelu_fusion.h"
#include "c_ops/fusion/reduce_fusion.h"
#include "c_ops/fusion/scale_fusion.h"
#include "c_ops/fusion/sub_fusion.h"
#include "c_ops/fusion/tile_fusion.h"
#include "c_ops/fusion/topk_fusion.h"
#include "c_ops/gelu.h"
#include "c_ops/leaky_relu.h"
#include "c_ops/reduce_all.h"
#include "c_ops/reduce_asum.h"
#include "c_ops/reduce_max.h"
#include "c_ops/reduce_mean.h"
#include "c_ops/reduce_min.h"
#include "c_ops/reduce_prod.h"
#include "c_ops/reduce_sum.h"
#include "c_ops/reduce_sum_square.h"
#include "c_ops/relu.h"
#include "c_ops/relu6.h"
#include "c_ops/sigmoid.h"
#include "c_ops/tanh.h"

namespace mindspore {
namespace opt {
namespace {
std::map<std::string, mindspore::ActivationType> activation_map = {
  {kNameAbs, mindspore::ABS},         {kNameElu, mindspore::ELU},
  {kNameGeLU, mindspore::GELU},       {kNameLeakyRelu, mindspore::LEAKY_RELU},
  {kNameReLU, mindspore::RELU},       {kNameReLU6, mindspore::RELU6},
  {kNameSigmoid, mindspore::SIGMOID}, {kNameTanh, mindspore::TANH}};

std::map<std::string, mindspore::ReduceMode> reduce_map = {
  {kNameReduceAll, mindspore::Reduce_All}, {kNameReduceASum, mindspore::Reduce_ASum},
  {kNameReduceMax, mindspore::Reduce_Max}, {kNameReduceMean, mindspore::Reduce_Mean},
  {kNameReduceMin, mindspore::Reduce_Min}, {kNameReduceProd, mindspore::Reduce_Prod},
  {kNameReduceSum, mindspore::Reduce_Sum}, {kNameReduceSumSquare, mindspore::Reduce_Sum_Square}};

template <typename T>
int MoveAttrMapCommon(const ValueNodePtr &value_node) {
  MS_ASSERT(value_node != nullptr);
  auto src_prim = GetValueNode<PrimitivePtr>(value_node);
  if (src_prim == nullptr) {
    MS_LOG(ERROR) << "value node is invalid.";
    return lite::RET_ERROR;
  }
  auto dst_prim = std::make_shared<T>();
  MS_ASSERT(dst_prim != nullptr);
  dst_prim->SetAttrs(src_prim->attrs());
  value_node->set_value(dst_prim);
  return lite::RET_OK;
}

int MoveAttrMapActivation(const ValueNodePtr &value_node) {
  MS_ASSERT(value_node != nullptr);
  auto src_prim = GetValueNode<PrimitivePtr>(value_node);
  if (src_prim == nullptr) {
    MS_LOG(ERROR) << "value node is invalid.";
    return lite::RET_ERROR;
  }
  auto dst_prim = std::make_shared<mindspore::Activation>();
  MS_ASSERT(dst_prim != nullptr);
  dst_prim->SetAttrs(src_prim->attrs());
  auto iter = activation_map.find(src_prim->name());
  if (iter == activation_map.end()) {
    MS_LOG(ERROR) << "activation mode is unsupport.";
    return lite::RET_ERROR;
  }
  dst_prim->set_activation_type(iter->second);
  value_node->set_value(dst_prim);
  return lite::RET_OK;
}

int MoveAttrMapReduce(const ValueNodePtr &value_node) {
  MS_ASSERT(value_node != nullptr);
  auto src_prim = GetValueNode<PrimitivePtr>(value_node);
  if (src_prim == nullptr) {
    MS_LOG(ERROR) << "value node is invalid.";
    return lite::RET_ERROR;
  }
  auto dst_prim = std::make_shared<mindspore::ReduceFusion>();
  MS_ASSERT(dst_prim != nullptr);
  dst_prim->SetAttrs(src_prim->attrs());
  auto iter = reduce_map.find(src_prim->name());
  if (iter == reduce_map.end()) {
    MS_LOG(ERROR) << "reduce mode is unsupport.";
    return lite::RET_ERROR;
  }
  dst_prim->set_mode(iter->second);
  value_node->set_value(dst_prim);
  return lite::RET_OK;
}

int MoveAttrMapConv2D(const ValueNodePtr &value_node) {
  MS_ASSERT(value_node != nullptr);
  auto src_prim = GetValueNode<PrimitivePtr>(value_node);
  if (src_prim == nullptr) {
    MS_LOG(ERROR) << "value node is invalid.";
    return lite::RET_ERROR;
  }
  auto dst_prim = std::make_shared<mindspore::Conv2DFusion>();
  MS_ASSERT(dst_prim != nullptr);
  dst_prim->SetAttrs(src_prim->attrs());
  if (dst_prim->GetAttr(kStride) != nullptr) {
    auto stride = dst_prim->get_stride();
    std::vector<int64_t> new_stride = {stride[2], stride[3]};
    dst_prim->set_stride(new_stride);
  }
  if (dst_prim->GetAttr(kDilation) != nullptr) {
    auto dilation = dst_prim->get_dilation();
    std::vector<int64_t> new_dilation = {dilation[2], dilation[3]};
    dst_prim->set_dilation(new_dilation);
  }
  int64_t group = 1;
  if (dst_prim->GetAttr(kGroup) != nullptr) {
    group = dst_prim->get_group();
  }
  if (group > 1) {
    dst_prim->AddAttr(kIsDepthWise, MakeValue<bool>(true));
  }
  dst_prim->set_group(group);
  value_node->set_value(dst_prim);
  return lite::RET_OK;
}
}  // namespace

bool PrimitiveAdjustPass::Run(const FuncGraphPtr &func_graph) {
  if (this->fmk_type_ != lite::converter::FmkType_MS) {
    MS_LOG(INFO) << "The framework type of model should be mindir.";
    return lite::RET_OK;
  }
  MS_ASSERT(graph != nullptr);
  auto node_list = TopoSort(func_graph->get_return());
  int status = lite::RET_OK;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_ASSERT(cnode->size() > 0);
    auto value_node = cnode->input(0)->cast<ValueNodePtr>();
    if (value_node == nullptr) {
      MS_LOG(ERROR) << "cnode first input is invalid.";
      return false;
    }
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    MS_ASSERT(prim != nullptr);
    auto name = prim->name();
    auto adjust_func = PrimitiveAdjustRegistry::GetInstance()->GetPrimitiveCreator(name);
    if (adjust_func == nullptr) {
      MS_LOG(DEBUG) << "dont't need to adjust.";
      continue;
    }
    status = adjust_func(value_node);
    if (status != lite::RET_OK) {
      MS_LOG(ERROR) << "convert primitive failed.";
      return false;
    }
  }
  return true;
}

REGIST_PRIMITIVE_ADJUST(kNameAbs, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameAdd, MoveAttrMapCommon<mindspore::AddFusion>)
REGIST_PRIMITIVE_ADJUST(kNameAdder, MoveAttrMapCommon<mindspore::AdderFusion>)
REGIST_PRIMITIVE_ADJUST(kNameArgMax, MoveAttrMapCommon<mindspore::ArgMaxFusion>)
REGIST_PRIMITIVE_ADJUST(kNameArgMin, MoveAttrMapCommon<mindspore::ArgMinFusion>)
REGIST_PRIMITIVE_ADJUST(kNameAvgPool, MoveAttrMapCommon<mindspore::AvgPoolFusion>)
REGIST_PRIMITIVE_ADJUST(kNameBatchNorm, MoveAttrMapCommon<mindspore::FusedBatchNorm>)
REGIST_PRIMITIVE_ADJUST(kNameConv2DBackpropFilter, MoveAttrMapCommon<mindspore::Conv2DBackpropFilterFusion>)
REGIST_PRIMITIVE_ADJUST(kNameConv2DBackpropInput, MoveAttrMapCommon<mindspore::Conv2DBackpropInputFusion>)
REGIST_PRIMITIVE_ADJUST(kNameConv2D, MoveAttrMapConv2D)
REGIST_PRIMITIVE_ADJUST(kNameDepthWiseConv2D, MoveAttrMapConv2D)
REGIST_PRIMITIVE_ADJUST(kNameConv2dTranspose, MoveAttrMapCommon<mindspore::Conv2dTransposeFusion>)
REGIST_PRIMITIVE_ADJUST(kNameDiv, MoveAttrMapCommon<mindspore::DivFusion>)
REGIST_PRIMITIVE_ADJUST(kNameElu, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameExp, MoveAttrMapCommon<mindspore::ExpFusion>)
REGIST_PRIMITIVE_ADJUST(kNameGeLU, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameL2Normalize, MoveAttrMapCommon<mindspore::L2NormalizeFusion>)
REGIST_PRIMITIVE_ADJUST(kNameLayerNorm, MoveAttrMapCommon<mindspore::LayerNormFusion>)
REGIST_PRIMITIVE_ADJUST(kNameLeakyRelu, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameMaxPool, MoveAttrMapCommon<mindspore::MaxPoolFusion>)
REGIST_PRIMITIVE_ADJUST(kNameMul, MoveAttrMapCommon<mindspore::MulFusion>)
REGIST_PRIMITIVE_ADJUST(kNamePad, MoveAttrMapCommon<mindspore::PadFusion>)
REGIST_PRIMITIVE_ADJUST(kNameReduceAll, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceASum, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceMax, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceMean, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceMin, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceProd, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceSum, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReduceSumSquare, MoveAttrMapReduce)
REGIST_PRIMITIVE_ADJUST(kNameReLU, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameReLU6, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNamePReLU, MoveAttrMapCommon<mindspore::PReLUFusion>)
REGIST_PRIMITIVE_ADJUST(kNameScale, MoveAttrMapCommon<mindspore::ScaleFusion>)
REGIST_PRIMITIVE_ADJUST(kNameSigmoid, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameSub, MoveAttrMapCommon<mindspore::SubFusion>)
REGIST_PRIMITIVE_ADJUST(kNameTanh, MoveAttrMapActivation)
REGIST_PRIMITIVE_ADJUST(kNameTile, MoveAttrMapCommon<mindspore::TileFusion>)
REGIST_PRIMITIVE_ADJUST(kNameTopK, MoveAttrMapCommon<mindspore::TopKFusion>)

}  // namespace opt
}  // namespace mindspore
