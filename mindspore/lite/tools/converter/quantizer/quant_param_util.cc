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

#include "mindspore/lite/tools/converter/quantizer/quant_param_util.h"
#include "mindspore/ccsrc/plugin/device/cpu/kernel/nnacl/op_base.h"

namespace mindspore::lite::quant {
QuantParamVector GetQuantParam(const tensor::TensorPtr &tensor) {
  MS_CHECK_TRUE_RET(tensor != nullptr, {});
  auto tensor_quant_params = tensor->quant_params();
  if (tensor_quant_params.empty()) {
    MS_LOG(INFO) << "Tensor quant_params is empty.";
    return {};
  }
  auto tensor_quant_param = tensor_quant_params.front();
  MS_CHECK_TRUE_RET(tensor_quant_param != nullptr, {});

  QuantParamVector quant_params;
  LinearQuantParam quant_param;

  // attr scale
  auto scale_valueptr = tensor_quant_param->GetAttr(kAttrScaleName);
  MS_CHECK_TRUE_MSG(scale_valueptr != nullptr, {}, "Scale valueptr is nullptr.");
  auto scale_ptr = scale_valueptr->cast<ScaleValuePtr>();
  quant_param.scale = scale_ptr->Scale();
  // attr zero_point
  auto zero_point_valueptr = tensor_quant_param->GetAttr(kAttrZeroPointName);
  MS_CHECK_TRUE_MSG(zero_point_valueptr != nullptr, {}, "zero_point valueptr is nullptr.");
  auto zero_point_ptr = zero_point_valueptr->cast<ZeroPointValuePtr>();
  quant_param.zeroPoint = zero_point_ptr->ZeroPoint();
  // attr min
  auto min_valueptr = tensor_quant_param->GetAttr(kAttrMinName);
  MS_CHECK_TRUE_MSG(min_valueptr != nullptr, {}, "min valueptr is nullptr.");
  auto min_ptr = min_valueptr->cast<MinValuePtr>();
  quant_param.min = min_ptr->Min();
  // attr max
  auto max_valueptr = tensor_quant_param->GetAttr(kAttrMaxName);
  MS_CHECK_TRUE_MSG(max_valueptr != nullptr, {}, "max valueptr is nullptr.");
  auto max_ptr = max_valueptr->cast<MaxValuePtr>();
  quant_param.max = max_ptr->Max();
  // attr narrowRange
  auto narrow_range_valueptr = tensor_quant_param->GetAttr(kAttrNarrowRangeName);
  MS_CHECK_TRUE_MSG(narrow_range_valueptr != nullptr, {}, "narrow_range valueptr is nullptr.");
  auto narrow_range_ptr = narrow_range_valueptr->cast<NarrowRangeValuePtr>();
  quant_param.narrowRange = narrow_range_ptr->NarrowRange();
  // attr bitNumber
  auto bit_number_valueptr = tensor_quant_param->GetAttr(kAttrBitNumberName);
  MS_CHECK_TRUE_MSG(bit_number_valueptr != nullptr, {}, "bit_number valueptr is nullptr.");
  auto bit_number_ptr = bit_number_valueptr->cast<BitNumberValuePtr>();
  quant_param.numberBit = bit_number_ptr->BitNumber();
  // attr inited
  auto inited_valueptr = tensor_quant_param->GetAttr(kAttrInitedName);
  MS_CHECK_TRUE_MSG(inited_valueptr != nullptr, {}, "inited valueptr is nullptr.");
  auto inited_ptr = inited_valueptr->cast<InitedValuePtr>();
  quant_param.inited = inited_ptr->Inited();
  // attr varCorr
  auto var_corr_valueptr = tensor_quant_param->GetAttr(kAttrVarCorrName);
  MS_CHECK_TRUE_MSG(var_corr_valueptr != nullptr, {}, "var_corr valueptr is nullptr.");
  auto var_corr_ptr = var_corr_valueptr->cast<VarCorrValuePtr>();
  quant_param.varCorr = var_corr_ptr->VarCorr();
  // attr meanCorr
  auto mean_corr_valueptr = tensor_quant_param->GetAttr(kAttrMeanCorrName);
  MS_CHECK_TRUE_MSG(mean_corr_valueptr != nullptr, {}, "mean_corr valueptr is nullptr.");
  auto mean_corr_ptr = mean_corr_valueptr->cast<MeanCorrValuePtr>();
  quant_param.meanCorr = mean_corr_ptr->MeanCorr();
  // attr dstDtype
  auto dst_dtype_valueptr = tensor_quant_param->GetAttr(kAttrDstDtypeName);
  MS_CHECK_TRUE_MSG(dst_dtype_valueptr != nullptr, {}, "dst_dtype valueptr is nullptr.");
  auto dst_dtype_ptr = dst_dtype_valueptr->cast<DstDtypeValuePtr>();
  quant_param.dstDtype = dst_dtype_ptr->DstDtype();
  // attr roundType
  auto round_type_valueptr = tensor_quant_param->GetAttr(kAttrRoundTypeName);
  MS_CHECK_TRUE_MSG(round_type_valueptr != nullptr, {}, "round_type valueptr is nullptr.");
  auto round_type_ptr = round_type_valueptr->cast<RoundTypeValuePtr>();
  quant_param.roundType = round_type_ptr->RoundType();
  // attr multiplier
  auto multiplier_valueptr = tensor_quant_param->GetAttr(kAttrMultiplierName);
  MS_CHECK_TRUE_MSG(multiplier_valueptr != nullptr, {}, "multiplier valueptr is nullptr.");
  auto multiplier_ptr = multiplier_valueptr->cast<MultiplierValuePtr>();
  quant_param.multiplier = multiplier_ptr->Multiplier();

  quant_params.push_back(quant_param);
  return quant_params;
}

int SetQuantParam(tensor::TensorPtr tensor, const std::vector<LinearQuantParam> &quant_params) {
  MS_CHECK_TRUE_RET(tensor != nullptr, RET_ERROR);
  if (quant_params.empty()) {
    MS_LOG(INFO) << "Tensor quant_params is empty.";
    return RET_NO_CHANGE;
  }
  std::vector<std::shared_ptr<QuantizationParam>> tensor_quant_params;
  for (size_t index = 0; index < quant_params.size(); ++index) {
    auto quant_param = quant_params.at(index);

    auto scale_valueptr = std::make_shared<ScaleValue>(quant_param.scale);
    MS_CHECK_TRUE_RET(scale_valueptr != nullptr, RET_ERROR);
    auto zero_point_valueptr = std::make_shared<ZeroPointValue>(quant_param.zeroPoint);
    MS_CHECK_TRUE_RET(zero_point_valueptr != nullptr, RET_ERROR);
    auto min_valueptr = std::make_shared<MinValue>(quant_param.min);
    MS_CHECK_TRUE_RET(min_valueptr != nullptr, RET_ERROR);
    auto max_valueptr = std::make_shared<MaxValue>(quant_param.max);
    MS_CHECK_TRUE_RET(max_valueptr != nullptr, RET_ERROR);
    auto narrow_range_valueptr = std::make_shared<NarrowRangeValue>(quant_param.narrowRange);
    MS_CHECK_TRUE_RET(narrow_range_valueptr != nullptr, RET_ERROR);
    auto bit_number_valueptr = std::make_shared<BitNumberValue>(quant_param.numberBit);
    MS_CHECK_TRUE_RET(bit_number_valueptr != nullptr, RET_ERROR);
    auto inited_valueptr = std::make_shared<InitedValue>(quant_param.inited);
    MS_CHECK_TRUE_RET(inited_valueptr != nullptr, RET_ERROR);
    auto var_corr_valueptr = std::make_shared<VarCorrValue>(quant_param.varCorr);
    MS_CHECK_TRUE_RET(var_corr_valueptr != nullptr, RET_ERROR);
    auto mean_corr_valueptr = std::make_shared<MeanCorrValue>(quant_param.meanCorr);
    MS_CHECK_TRUE_RET(mean_corr_valueptr != nullptr, RET_ERROR);
    auto dst_dtype_valueptr = std::make_shared<DstDtypeValue>(quant_param.dstDtype);
    MS_CHECK_TRUE_RET(dst_dtype_valueptr != nullptr, RET_ERROR);
    auto round_type_valueptr = std::make_shared<RoundTypeValue>(quant_param.roundType);
    MS_CHECK_TRUE_RET(round_type_valueptr != nullptr, RET_ERROR);
    auto multiplier_valueptr = std::make_shared<MultiplierValue>(quant_param.multiplier);
    MS_CHECK_TRUE_RET(multiplier_valueptr != nullptr, RET_ERROR);

    std::shared_ptr<QuantizationParam> tensor_quant_pamram = std::make_shared<QuantizationParam>();
    MS_CHECK_TRUE_RET(tensor_quant_pamram != nullptr, RET_ERROR);
    tensor_quant_pamram->AddAttr(kAttrScaleName, scale_valueptr);
    tensor_quant_pamram->AddAttr(kAttrZeroPointName, zero_point_valueptr);
    tensor_quant_pamram->AddAttr(kAttrMinName, min_valueptr);
    tensor_quant_pamram->AddAttr(kAttrMaxName, max_valueptr);
    tensor_quant_pamram->AddAttr(kAttrNarrowRangeName, narrow_range_valueptr);
    tensor_quant_pamram->AddAttr(kAttrBitNumberName, bit_number_valueptr);
    tensor_quant_pamram->AddAttr(kAttrInitedName, inited_valueptr);
    tensor_quant_pamram->AddAttr(kAttrVarCorrName, var_corr_valueptr);
    tensor_quant_pamram->AddAttr(kAttrMeanCorrName, mean_corr_valueptr);
    tensor_quant_pamram->AddAttr(kAttrDstDtypeName, dst_dtype_valueptr);
    tensor_quant_pamram->AddAttr(kAttrRoundTypeName, round_type_valueptr);
    tensor_quant_pamram->AddAttr(kAttrMultiplierName, multiplier_valueptr);

    tensor_quant_params.push_back(tensor_quant_pamram);
  }

  tensor->set_quant_param(tensor_quant_params);
  return RET_OK;
}
}  // namespace mindspore::lite::quant
