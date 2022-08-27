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
#include "tools/converter/quantizer/quant_helper/supplement_weight_quant_param_pass.h"
#include <set>
#include <memory>
#include <vector>
#include "ops/primitive_c.h"
#include "tools/converter/ops/ops_def.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/utils.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "tools/converter/quantizer/quant_params.h"
#include "tools/converter/quantizer/fixed_bit_weight_quantization.h"
#include "tools/common/node_util.h"
#include "src/common/quant_utils.h"

namespace mindspore::lite::quant {
namespace {
const std::set<PrimitivePtr> kSupportWeightOperators = {prim::kPrimConv2DFusion, prim::kPrimConv2dTransposeFusion,
                                                        prim::kPrimMatMulFusion, prim::kPrimFullConnection,
                                                        prim::kPrimLstm,         prim::kPrimGather,
                                                        prim::kPrimAdam,         prim::kPrimSGD,
                                                        prim::kPrimApplyMomentum};

const std::set<PrimitivePtr> kPerchannelOperators = {prim::kPrimConv2DFusion, prim::kPrimConv2dTransposeFusion,
                                                     prim::kPrimDepthWiseConv2DFusion};
}  // namespace

// Check QuantType_QUANT_ALL cnode, whether lacking the weight quant param
bool SupplementWeightQuantParamPass::CheckLackWeightQuant(const CNodePtr &cnode) {
  auto quant_holder = GetCNodeQuantHolder(cnode);
  MS_CHECK_TRUE_RET(quant_holder != nullptr, false);
  if (quant_holder->quant_type() != schema::QuantType_QUANT_ALL) {
    return false;
  }
  bool lack_weight_quant = false;
  bool is_activation_quantizied = false;
  for (size_t index = 1; index < cnode->size(); index++) {
    auto input_node = cnode->input(index);
    if (IsGraphInput(input_node)) {
      continue;
    }
    // non-constants(CNode) have quantization parameters
    if (input_node->isa<mindspore::CNode>() && quant_holder->CheckInit(index - quant::kPrimOffset, true)) {
      is_activation_quantizied = true;
      continue;
    } else if (input_node->isa<mindspore::Parameter>()) {
      if (index == THIRD_INPUT + 1 && quant::CheckNodeInSet(cnode, quant::kHasBiasOperator)) {
        continue;
      }
      // Constants lack quantization parameters
      if (!quant_holder->CheckInit(index - quant::kPrimOffset, true) && is_activation_quantizied) {
        lack_weight_quant = true;
        break;
      }
    }
  }
  return lack_weight_quant;
}

int SupplementWeightQuantParamPass::DoWeightQuant(const CNodePtr &cnode) {
  auto primitive = GetValueNode<std::shared_ptr<ops::PrimitiveC>>(cnode->input(0));
  if (primitive == nullptr) {
    MS_LOG(WARNING) << cnode->fullname_with_scope() << " : primitive is nullptr";
    return RET_ERROR;
  }
  if (!quant::CheckNodeInSet(cnode, kSupportWeightOperators)) {
    MS_LOG(INFO) << cnode->fullname_with_scope() << " of type: " << primitive->name() << " dont need weight quant.";
    return RET_NO_CHANGE;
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
  if (quant::CheckNodeInSet(cnode, kPerchannelOperators)) {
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
    int preferred_dim = quant::GetPreferredDim(cnode, idx - 1, quant::ConvertShapeVectorToInt32(tensor_info->shape()));
    quant::FixedBitWeightQuantization fixed_bit_quant;

    auto status = fixed_bit_quant.QuantFilter(parameter, tensor_info, primitive, schema::QuantType_WeightQuant,
                                              quant_max, quant_min, bit_num, weight_quant_type, kNumberTypeInt8,
                                              idx - 1, preferred_dim, symmetric, false, false);
    if (status == RET_NO_CHANGE) {
      continue;
    } else if (status != RET_OK) {
      MS_LOG(ERROR) << "QuantFilter failed : " << status;
      return RET_ERROR;
    }
    auto quant_param_holder = quant::GetCNodeQuantHolder(cnode);
    MS_CHECK_TRUE_MSG(quant_param_holder != nullptr, false, "Primitive quant param holder nullptr.");
    quant_param_holder->set_quant_type(schema::QuantType_QUANT_ALL);
  }
  return RET_OK;
}

int SupplementWeightQuantParamPass::Supplement() {
  CHECK_NULL_RETURN(func_graph_);
  for (auto &cnode : func_graph_->GetOrderedCnodes()) {
    if (!CheckLackWeightQuant(cnode)) {
      continue;
    }
    auto status = DoWeightQuant(cnode);
    if (status == RET_NO_CHANGE) {
      continue;
    } else if (status != RET_OK) {
      MS_LOG(ERROR) << "DoWeightQuant failed, cnode name: " << cnode->fullname_with_scope();
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant
