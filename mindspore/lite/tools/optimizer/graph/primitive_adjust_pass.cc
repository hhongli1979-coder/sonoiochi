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
#include "c_ops/depthwise_conv2d.h"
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

namespace mindspore {
namespace opt {
namespace {
std::map<std::string, mindspore::ActivationType> activation_map = {
  {"Abs", mindspore::ABS},         {"Elu", mindspore::ELU},
  {"GeLU", mindspore::GELU},       {"LeakyRelu", mindspore::LEAKY_RELU},
  {"ReLU", mindspore::RELU},       {"Relu6", mindspore::RELU6},
  {"Sigmoid", mindspore::SIGMOID}, {"Tanh", mindspore::TANH}};

std::map<std::string, mindspore::ReduceMode> reduce_map = {
  {"ReduceAll", mindspore::Reduce_All}, {"ReduceASum", mindspore::Reduce_ASum},
  {"ReduceMax", mindspore::Reduce_Max}, {"ReduceMean", mindspore::Reduce_Mean},
  {"ReduceMin", mindspore::Reduce_Min}, {"ReduceProd", mindspore::Reduce_Prod},
  {"ReduceSum", mindspore::Reduce_Sum}, {"ReduceSumSquare", mindspore::Reduce_Sum_Square}};

template <typename T>
int MoveAttrMapCommon(const ValueNodePtr &value_node) {
  MS_ASSERT(value_node != nullptr);
  auto src_prim = GetValueNode<PrimitiveCPtr>(value_node);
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
  auto src_prim = GetValueNode<PrimitiveCPtr>(value_node);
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
  auto src_prim = GetValueNode<PrimitiveCPtr>(value_node);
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
    auto prim = GetValueNode<PrimitiveCPtr>(cnode->input(0));
    MS_ASSERT(prim != nullptr);
    auto name = prim->name();
    if (name == kNameAdd) {
      status = MoveAttrMapCommon<mindspore::AddFusion>(value_node);
    } else if (name == kNameAdder) {
      status = MoveAttrMapCommon<mindspore::AdderFusion>(value_node);
    } else if (name == kNameArgMax) {
      status = MoveAttrMapCommon<mindspore::ArgMaxFusion>(value_node);
    } else if (name == kNameArgMin) {
      status = MoveAttrMapCommon<mindspore::ArgMinFusion>(value_node);
    } else if (name == kNameAvgPool) {
      status = MoveAttrMapCommon<mindspore::AvgPoolFusion>(value_node);
    } else if (name == kNameConv2DBackpropFilter) {
      status = MoveAttrMapCommon<mindspore::Conv2DBackpropFilterFusion>(value_node);
    } else if (name == kNameConv2DBackpropInput) {
      status = MoveAttrMapCommon<mindspore::Conv2DBackpropInputFusion>(value_node);
    } else if (name == kNameConv2D) {
      status = MoveAttrMapCommon<mindspore::Conv2DFusion>(value_node);
    } else if (name == kNameDepthWiseConv2D) {
      status = MoveAttrMapCommon<mindspore::Conv2DFusion>(value_node);
      prim = GetValueNode<PrimitiveCPtr>(value_node);
      prim->AddAttr(kIsDepthWise, MakeValue<bool>(true));
    } else if (name == kNameConv2dTranspose) {
      status = MoveAttrMapCommon<mindspore::Conv2dTransposeFusion>(value_node);
    } else if (name == kNameDiv) {
      status = MoveAttrMapCommon<mindspore::DivFusion>(value_node);
    } else if (name == kNameExp) {
      status = MoveAttrMapCommon<mindspore::ExpFusion>(value_node);
    } else if (name == kNameL2Normalize) {
      status = MoveAttrMapCommon<mindspore::L2NormalizeFusion>(value_node);  // need to edit: espilon according to fmk
    } else if (name == kNameLayerNorm) {
      status =
        MoveAttrMapCommon<mindspore::LayerNormFusion>(value_node);  // need to edit: espilon and elementwise_affine
    } else if (name == kNameMaxPool) {
      status = MoveAttrMapCommon<mindspore::MaxPoolFusion>(value_node);
    } else if (name == kNameMul) {
      status = MoveAttrMapCommon<mindspore::MulFusion>(value_node);
    } else if (name == kNamePad) {
      status = MoveAttrMapCommon<mindspore::PadFusion>(value_node);
    } else if (name == kNamePReLU) {
      status = MoveAttrMapCommon<mindspore::PReLUFusion>(value_node);
    } else if (name == kNameScale) {
      status = MoveAttrMapCommon<mindspore::ScaleFusion>(value_node);
    } else if (name == kNameSub) {
      status = MoveAttrMapCommon<mindspore::SubFusion>(value_node);
    } else if (name == kNameTile) {
      status = MoveAttrMapCommon<mindspore::TileFusion>(value_node);
    } else if (name == kNameTopK) {
      status = MoveAttrMapCommon<mindspore::TopKFusion>(value_node);
    } else if (activation_map.find(name) != activation_map.end()) {
      status = MoveAttrMapActivation(value_node);
    } else if (reduce_map.find(name) != reduce_map.end()) {
      status = MoveAttrMapReduce(value_node);
    }

    if (status != lite::RET_OK) {
      MS_LOG(ERROR) << "convert primitive failed.";
      return false;
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
