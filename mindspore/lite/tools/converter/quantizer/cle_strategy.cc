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

#include "tools/converter/quantizer/cle_strategy.h"
#include <memory>
#include <vector>
#include "tools/converter/quantizer/cle_pattern.h"
#include "include/errorcode.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/anf_exporter/fetch_content.h"
#include "ops/fusion/conv2d_fusion.h"
#include "src/common/log_util.h"
#include "tools/common/statistic_utils.h"
#include "tools/converter/quantizer/quantize_util.h"

namespace mindspore::lite::quant {
using lite::RET_ERROR;
using lite::RET_OK;
int CLEStrategy::ReplaceRelu6ToRelu() {
  // Optimize with pattern.
  auto cnodes = func_graph_->GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    if (opt::CheckPrimitiveType(cnode, prim::kPrimConv2DFusion)) {
      auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
      auto name = cnode->fullname_with_scope();
      auto conv2d = primitive->cast<std::shared_ptr<ops::Conv2DFusion>>();
      if (conv2d->HasAttr(ops::kActivationType) && conv2d->get_activation_type() == RELU6) {
        MS_LOG(INFO) << name << " replace relu6 to relu.";
        conv2d->set_activation_type(RELU);
      }
    }
  }
  return RET_OK;
}

int CLEStrategy::Run() {
  auto ret = ReplaceRelu6ToRelu();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Replace Relu6 to Relu failed.";
    return ret;
  }
  ret = FindPatten();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Find patten failed.";
    return ret;
  }
  ret = WeightEqualization();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Weight equalization failed.";
    return ret;
  }
  return RET_OK;
}

int CLEStrategy::FindPatten() {
  cle_pattern_ = new (std::nothrow) CLEPattern();
  CHECK_NULL_RETURN(cle_pattern_);
  (void)static_cast<opt::Pass *>(cle_pattern_)->Run(func_graph_);
  return RET_OK;
}

int CLEStrategy::CalcRange(const CNodePtr &cnode, std::vector<float> *ranges, int preferred_dim) {
  CHECK_NULL_RETURN(ranges);
  CHECK_NULL_RETURN(cnode);
  size_t weight_index = 2;
  auto weight = cnode->input(weight_index);
  int status;
  DataInfo data_info;
  if (weight->isa<Parameter>()) {
    status = FetchDataFromParameterNode(cnode, weight_index, converter::kFmkTypeMs, &data_info, true);
  } else if (weight->isa<ValueNode>()) {
    status = FetchDataFromValueNode(cnode, weight_index, converter::kFmkTypeMs, false, &data_info, true);
  } else {
    return RET_NO_CHANGE;
  }

  if (status != RET_OK) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " fetch data failed";
    return status;
  }

  auto data = reinterpret_cast<float *>(data_info.data_.data());
  if (data == nullptr) {
    MS_LOG(ERROR) << "data is nullptr. " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(primitive);
  size_t element_cnt = data_info.data_.size() / sizeof(float);

  std::map<int, MinMax> per_channel_min_max;
  status = GetAllChannelMinMax(data, element_cnt, data_info.shape_, preferred_dim, &per_channel_min_max);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Get all channel min max failed.";
    return status;
  }

  for (auto min_max_map : per_channel_min_max) {
    float min = min_max_map.second.min;
    float max = min_max_map.second.max;
    ranges->push_back(max - min);
  }
  return RET_OK;
}

CLEStrategy::~CLEStrategy() {
  if (cle_pattern_ != nullptr) {
    delete cle_pattern_;
    cle_pattern_ = nullptr;
  }
}

int CLEStrategy::CalcScaleWithTwoLayer(const CombinationLayer2 &layer_group, std::vector<double> *scales) {
  std::vector<float> range1;
  std::vector<float> range2;
  int channel_in = 3;
  int channel_out = 0;
  auto ret = CalcRange(layer_group.layer1, &range1, channel_out);
  if (ret != RET_OK && ret != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "Calc range1 failed.";
    return ret;
  }
  ret = CalcRange(layer_group.layer2, &range2, channel_in);
  if (ret != RET_OK && ret != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "Calc range2 failed.";
    return ret;
  }
  if (range1.size() != range2.size()) {
    MS_LOG(ERROR) << layer_group.layer1->fullname_with_scope() << " range1.size:" << range1.size() << " "
                  << layer_group.layer2->fullname_with_scope() << " range2.size:" << range2.size();
    return RET_ERROR;
  }
  for (size_t i = 0; i < range1.size(); i++) {
    // scale = range1 / sqrt(range1 * range2)
    auto scale = range1.at(i) * (1.0f / sqrt(range1.at(i) * range2.at(i)));
    scales->push_back(scale);
  }
  return RET_OK;
}

int CLEStrategy::CalcScaleWithThreeLayer(const CombinationLayer3 &layer_group, std::vector<double> *scales1,
                                         std::vector<double> *scales2) {
  std::vector<float> range1;
  std::vector<float> range2;
  std::vector<float> range3;
  int channel_in = 3;
  int channel_out = 0;
  auto ret = CalcRange(layer_group.layer1, &range1, channel_out);
  if (ret != RET_OK && ret != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "Calc range1 failed.";
    return ret;
  }
  ret = CalcRange(layer_group.layer2, &range2, channel_out);
  if (ret != RET_OK && ret != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "Calc range2 failed.";
    return ret;
  }
  ret = CalcRange(layer_group.layer3, &range3, channel_in);
  if (ret != RET_OK && ret != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "Calc range2 failed.";
    return ret;
  }
  if (range1.size() != range2.size() || range1.size() != range3.size()) {
    MS_LOG(ERROR) << layer_group.layer1->fullname_with_scope() << " range1.size:" << range1.size() << " "
                  << layer_group.layer2->fullname_with_scope() << " range2.size:" << range2.size() << " "
                  << layer_group.layer3->fullname_with_scope() << " range3.size:" << range3.size() << " ";
    return RET_ERROR;
  }
  // compute scale1 and scale2 using :
  // scale1 = range1/cubeRoot(range1 * range2 * range3)
  // scale2 = cubeRoot(range1 * range2 * range3)/range3
  for (size_t i = 0; i < range1.size(); i++) {
    auto cube_root = std::pow(range1.at(i) * range2.at(i) * range3.at(i), 1 / 3);
    auto scale1 = range1.at(i) / cube_root;
    scales1->push_back(scale1);
    auto scale2 = cube_root / range3.at(i);
    scales2->push_back(scale2);
  }
  return RET_OK;
}

int CLEStrategy::WeightEqualization() {
  auto combination_layer2_groups = cle_pattern_->GetCombinationLayer2();
  for (const auto &group : combination_layer2_groups) {
    std::vector<double> scales;
    auto ret = CalcScaleWithTwoLayer(group, &scales);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Calc scale with two layer failed.";
      return ret;
    }
  }

  auto combination_layer3_groups = cle_pattern_->GetCombinationLayer3();
  for (const auto &group : combination_layer3_groups) {
    std::vector<double> scales1;
    std::vector<double> scales2;
    auto ret = CalcScaleWithThreeLayer(group, &scales1, &scales2);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Calc scale with three layer failed.";
      return ret;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant
