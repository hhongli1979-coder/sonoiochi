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

#include "tools/optimizer/fusion/conv_pad_fusion.h"
#include <memory>
#include <vector>
#include <unordered_map>
#include "tools/common/tensor_util.h"
#include "ops/fusion/pad_fusion.h"
#include "ops/fusion/conv2d_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kPadInputsLength = 3;
constexpr size_t kConvInputIndex = 1;
constexpr size_t kConvNoBiasLen = 3;
constexpr size_t kConvWithBiasLen = 4;
constexpr size_t kTop = 2;
constexpr size_t kBottom = 3;
constexpr size_t kLeft = 4;
constexpr size_t kRight = 5;

void ReplaceParamsAndNodes(const FuncGraphPtr &func_graph, const CNodePtr &conv_cnode, const CNodePtr &pad_cnode) {
  auto paddings = pad_cnode->input(kInputIndexTwo)->cast<ParameterPtr>();
  auto pad_list = std::dynamic_pointer_cast<tensor::Tensor>(paddings->default_param());
  auto pad_data = static_cast<int32_t *>(pad_list->data_c());

  std::vector<int64_t> pad_list_data;
  pad_list_data.push_back(pad_data[kTop]);
  pad_list_data.push_back(pad_data[kBottom]);
  pad_list_data.push_back(pad_data[kLeft]);
  pad_list_data.push_back(pad_data[kRight]);

  auto conv_primitive = GetValueNode<std::shared_ptr<ops::Conv2DFusion>>(conv_cnode->input(0));
  MS_ASSERT(conv_primitive != nullptr);
  conv_primitive->set_pad_list(pad_list_data);
  conv_primitive->set_pad_mode(PadMode::PAD);

  // delete padFusion
  auto manager = func_graph->manager();
  manager->Replace(pad_cnode, pad_cnode->input(1));
}

bool IsPrimitiveProper(const CNodePtr &conv_cnode, const CNodePtr &pad_cnode) {
  if (!utils::isa<Parameter>(pad_cnode->input(kInputIndexTwo))) {
    return false;
  }
  auto pad_primitive = GetValueNode<std::shared_ptr<ops::PadFusion>>(pad_cnode->input(0));
  MS_ASSERT(pad_primitive != nullptr);
  int64_t pad_mode = pad_primitive->get_padding_mode();
  if (pad_mode != PaddingMode::CONSTANT) {
    return false;
  }

  auto conv_primitive = GetValueNode<std::shared_ptr<ops::Conv2DFusion>>(conv_cnode->input(0));
  MS_ASSERT(conv_primitive != nullptr);
  int64_t conv_pad_mode = conv_primitive->GetAttr(ops::kPadMode) == nullptr ? 0 : conv_primitive->get_pad_mode();
  if (conv_pad_mode != PadMode::VALID) {
    return false;
  }
  auto pad_list_node = conv_primitive->GetAttr(ops::kPadList);
  MS_ASSERT(conv_pad_list);
  std::vector<int64_t> pad_list = GetValue<std::vector<int64_t>>(pad_list_node);
  if (pad_list[kTop] != 0 || pad_list[kBottom] != 0 || pad_list[kLeft] != 0 || pad_list[kRight] != 0) {
    return false;
  }
  // auto pad_param = pad_cnode->input(kInputIndexTwo)->cast<ParameterPtr>();
  // MS_ASSERT(pad_param);
  // auto pad_tensor = std::dynamic_pointer_cast<tensor::Tensor>(pad_param->default_param());
  // auto pad_data = static_cast<int32_t *>(pad_tensor->data_c());
  // if (pad_data[kTop] != pad_data[kBottom] || pad_data[kTop] != pad_data[kLeft] || pad_data[kLeft] != pad_data[kRight]) {
  //   return false;
  // }
  return true;
}
}  // namespace

const VectorRef ConvPadFusion::DefinePadConvPattern() const {
  auto pad_var = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimPadFusion>);
  auto conv_var = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimConv2DFusion>);
  auto weight_var = std::make_shared<CondVar>(IsParamNode);
  auto bias_var = std::make_shared<SeqVar>();
  return VectorRef({conv_var, pad_var, weight_var, bias_var});
}

VectorRef ConvPadFusion::DefinePadTransposeConvPattern() const {
  auto transpose_var = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimTranspose>);
  auto conv_var = std::make_shared<CondVar>(IsConvNode);
  auto transpose_param = std::make_shared<CondVar>(IsParamNode);
  VectorRef transpose_conv_ref = VectorRef({conv_var, transpose_var, transpose_param});
  auto pad_var = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimPadFusion>);
  auto pad_params_var = std::make_shared<CondVar>(IsParamNode);
  VectorRef pad_ref = VectorRef({transpose_conv_ref, pad_var, pad_params_var});
  return pad_ref;
}

std::unordered_map<std::string, VectorRef> TransposeFusion::DefinePatterns() const {
  std::unordered_map<std::string, VectorRef> patterns;
  patterns["PadConvPatternName"] = DefinePadConvPattern();
  patterns["PadTransposeConvPatternName"] = DefinePadTransposeConvPattern();
  return patterns;
}

const AnfNodePtr ConvPadFusion::PadTransposeConvFusion() {

}

const AnfNodePtr ConvPadFusion::Process(const std::string &pattern_name, const FuncGraphPtr &func_graph,
                         const AnfNodePtr &node, const EquivPtr &equiv) const {
  if (CheckIfFuncGraphIsNull(func_graph) != lite::RET_OK || CheckIfAnfNodeIsNull(node) != lite::RET_OK) {
    return nullptr;
  }

  if (pattern_name == "PadTransposeConvPatternName") {
    return PadTransposeConvFusion(func_graph, node);
  }

  auto conv_cnode = node->cast<CNodePtr>();
  MS_ASSERT(conv_cnode != nullptr);
  if (conv_cnode->inputs().size() != kConvWithBiasLen && conv_cnode->inputs().size() != kConvNoBiasLen) {
    MS_LOG(WARNING) << "conv node inputs error ,name:" << conv_cnode->fullname_with_scope();
    return nullptr;
  }

  auto pad_cnode = conv_cnode->input(1)->cast<CNodePtr>();
  MS_ASSERT(pad_cnode != nullptr);
  if (CheckIfCNodeIsNull(pad_cnode) != lite::RET_OK || CheckInputSize(pad_cnode, kPadInputsLength) != lite::RET_OK) {
    MS_LOG(WARNING) << "pad node inputs error ,name:" << pad_cnode->fullname_with_scope();
    return nullptr;
  }

  if (!IsPrimitiveProper(conv_cnode, pad_cnode)) {
    MS_LOG(WARNING) << conv_cnode->fullname_with_scope() << " is not match with previous "
                    << pad_cnode->fullname_with_scope() << " op. Fusion failed!";
    return nullptr;
  }

  ReplaceParamsAndNodes(func_graph, conv_cnode, pad_cnode);
  return nullptr;
}

}  // namespace opt
}  // namespace mindspore
