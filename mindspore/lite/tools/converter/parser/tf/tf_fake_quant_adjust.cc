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

#include "tools/converter/parser/tf/tf_fake_quant_adjust.h"
#include <utility>
#include <memory>
#include <algorithm>
#include <set>
#include "ops/primitive_c.h"
#include "tools/converter/ops/ops_def.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/utils.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "tools/converter/quantizer/quant_params.h"
#include "tools/converter/quantizer/fixed_bit_weight_quantization.h"
#include "tools/common/node_util.h"
#include "src/common/quant_utils.h"

namespace mindspore {
namespace lite {
bool TFFakeQuantAdjust::SetQuantParam(const CNodePtr &cnode, const CNodePtr &post_cnode, size_t index) {
  MS_CHECK_TRUE_RET(post_cnode != nullptr, false);
  auto quant_param_holder = quant::GetCNodeQuantHolder(post_cnode);
  MS_CHECK_TRUE_MSG(quant_param_holder != nullptr, false, "Primitive quant param holder nullptr.");

  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  auto min_value = primitive->GetAttr("min");
  MS_CHECK_FALSE(min_value == nullptr, false);
  auto max_value = primitive->GetAttr("max");
  MS_CHECK_FALSE(max_value == nullptr, false);
  auto num_bits_value = primitive->GetAttr("num_bits");
  MS_CHECK_FALSE(num_bits_value == nullptr, false);
  auto narrow_range_value = primitive->GetAttr("narrow_range");
  MS_CHECK_FALSE(narrow_range_value == nullptr, false);

  std::vector<schema::QuantParamT> quant_params;
  schema::QuantParamT quant_param;
  auto real_min = GetValue<float>(min_value);
  auto real_max = GetValue<float>(max_value);
  auto bit_num = GetValue<int>(num_bits_value);
  bool narrow_range = GetValue<bool>(narrow_range_value);
  MS_LOG(DEBUG) << "min: " << real_min << " max: " << real_max << " bit_num: " << bit_num << " narrow_range"
                << narrow_range;
  auto ret = CalQuantizationParams(&quant_param, real_min, real_max, bit_num, narrow_range);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Failed to calculate quant params, post node name: " << post_cnode->fullname_with_scope();
    return false;
  }

  quant_params.push_back(quant_param);
  quant_param_holder->set_input_quant_param(index, quant_params);
  return true;
}

bool TFFakeQuantAdjust::RemoveFakeQuant(const FuncGraphPtr &func_graph) {
  for (auto &cnode : func_graph->GetOrderedCnodes()) {
    if (!opt::CheckPrimitiveType(cnode, std::make_unique<Primitive>(lite::kNameFakeQuantWithMinMaxVars))) {
      continue;
    }
    MS_CHECK_GE(cnode->inputs().size(), kInputSize1, false);
    auto manager = func_graph->manager();
    if (manager == nullptr) {
      manager = Manage(func_graph, true);
    }
    MS_CHECK_TRUE_RET(manager != nullptr, true);
    auto node_users = manager->node_users()[cnode];
    for (auto &node_user : node_users) {
      auto status = SetQuantParam(cnode, node_user.first->cast<CNodePtr>(), node_user.second - quant::kPrimOffset);
      if (!status) {
        MS_LOG(ERROR) << "Set quant param failed.";
        return false;
      }
      manager->SetEdge(node_user.first, node_user.second, cnode->inputs()[kIndex1]);
    }
  }
  return true;
}

bool TFFakeQuantAdjust::DoWeightQuant(const FuncGraphPtr &func_graph) {
  const std::set<PrimitivePtr> support_primitive_types = {prim::kPrimConv2DFusion, prim::kPrimConv2dTransposeFusion,
                                                          prim::kPrimMatMulFusion, prim::kPrimFullConnection,
                                                          prim::kPrimLstm,         prim::kPrimGather,
                                                          prim::kPrimAdam,         prim::kPrimSGD,
                                                          prim::kPrimApplyMomentum};
  const std::set<PrimitivePtr> perchannel_primitive_types = {prim::kPrimConv2DFusion, prim::kPrimConv2dTransposeFusion,
                                                             prim::kPrimDepthWiseConv2DFusion};

  for (auto &cnode : func_graph->GetOrderedCnodes()) {
    auto primitive = GetValueNode<std::shared_ptr<ops::PrimitiveC>>(cnode->input(0));
    if (primitive == nullptr) {
      MS_LOG(WARNING) << cnode->fullname_with_scope() << " : primitive is nullptr";
      continue;
    }
    if (!quant::CheckNodeInSet(cnode, support_primitive_types)) {
      MS_LOG(INFO) << cnode->fullname_with_scope() << " of type: " << primitive->name() << " dont need weight quant.";
      continue;
    }
    if (!CheckLackWeightQuant(cnode)) {
      continue;
    }
    MS_LOG(INFO) << cnode->fullname_with_scope() << " lack weight quant params.";

    // Init weight quant index.
    std::vector<int> weight_indices;
    if (opt::CheckPrimitiveType(cnode, prim::kPrimAdam)) {
      weight_indices = {2, 3};
    } else if (opt::CheckPrimitiveType(cnode, prim::kPrimSGD)) {
      weight_indices = {4, 6};
    } else if (opt::CheckPrimitiveType(cnode, prim::kPrimApplyMomentum)) {
      weight_indices = {2};
    } else {
      for (size_t i = 1; i < cnode->size(); ++i) {
        weight_indices.push_back(i);
      }
    }

    bool symmetric = false;
    int bit_num = 8;
    quant::WeightQuantType weight_quant_type = quant::WeightQuantType::FIXED_BIT_PER_LAYER;
    if (quant::CheckNodeInSet(cnode, perchannel_primitive_types)) {
      weight_quant_type = quant::WeightQuantType::FIXED_BIT_PER_CHANNEL;
      symmetric = true;
    }
    int quant_max = QuantMax(bit_num, false);
    int quant_min = QuantMin(bit_num, false, symmetric);
    for (auto idx : weight_indices) {
      auto input = cnode->input(idx);
      ParameterPtr parameter;
      tensor::TensorPtr tensor_info;
      quant::GetLiteParameter(input, &parameter, &tensor_info);
      if (parameter == nullptr || tensor_info == nullptr || tensor_info->data_type() != TypeId::kNumberTypeFloat32 ||
          tensor_info->compression_type() != kNoCompression) {
        MS_LOG(INFO) << "This op " << cnode->fullname_with_scope() << " dont need quant weight";
        continue;
      }
      int preferred_dim =
        quant::GetPreferredDim(cnode, idx - 1, quant::ConvertShapeVectorToInt32(tensor_info->shape()));
      quant::FixedBitWeightQuantization fixed_bit_quant;

      auto status = fixed_bit_quant.QuantFilter(parameter, tensor_info, primitive, schema::QuantType_WeightQuant,
                                                quant_max, quant_min, bit_num, weight_quant_type, kNumberTypeInt8,
                                                idx - 1, preferred_dim, symmetric, false, false);
      if (status == RET_NO_CHANGE) {
        continue;
      } else if (status != RET_OK) {
        MS_LOG(ERROR) << "QuantFilter failed : " << status;
        return false;
      }
      auto quant_param_holder = quant::GetCNodeQuantHolder(cnode);
      MS_CHECK_TRUE_MSG(quant_param_holder != nullptr, false, "Primitive quant param holder nullptr.");
      quant_param_holder->set_quant_type(schema::QuantType_QUANT_ALL);
    }  // for
  }
  return true;
}

bool TFFakeQuantAdjust::CheckLackWeightQuant(const CNodePtr &cnode) {
  auto quant_holder = quant::GetCNodeQuantHolder(cnode);
  if (quant_holder == nullptr) {
    MS_LOG(INFO) << cnode->fullname_with_scope() << " quant holder is nullptr.";
    return false;
  }
  bool is_activation_quantizied = false;
  bool is_lack_weight_quant = false;
  for (size_t index = 1; index < cnode->size(); index++) {
    auto input_node = cnode->input(index);
    if (IsGraphInput(input_node)) {
      continue;
    }
    // non-constants(CNode) don't include quantization parameters
    if (input_node->isa<mindspore::CNode>() && quant_holder->CheckInit(index - quant::kPrimOffset, true)) {
      is_activation_quantizied = true;
      continue;
    } else if (input_node->isa<mindspore::Parameter>()) {
      if (index == THIRD_INPUT + 1 && quant::CheckNodeInSet(cnode, quant::kHasBiasOperator)) {
        continue;
      }
      // Constants lack quantization parameters
      if (!quant_holder->CheckInit(index - quant::kPrimOffset, true) && is_activation_quantizied) {
        is_lack_weight_quant = true;
        break;
      }
    }
  }
  return is_lack_weight_quant;
}

bool TFFakeQuantAdjust::Adjust(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  if (!RemoveFakeQuant(func_graph)) {
    MS_LOG(ERROR) << "RemoveFakeQuant failed.";
    return false;
  }
  return true;
}
}  // namespace lite
}  // namespace mindspore
