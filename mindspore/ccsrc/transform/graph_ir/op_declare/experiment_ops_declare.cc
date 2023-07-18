/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "transform/graph_ir/op_declare/experiment_ops_declare.h"
#include <string>

namespace mindspore::transform {
// FlashAttentionScore
INPUT_MAP(FlashAttentionScore) = {
  {1, INPUT_DESC(query)},     {2, INPUT_DESC(key)},        {3, INPUT_DESC(value)},        {4, INPUT_DESC(atten_mask)},
  {5, INPUT_DESC(drop_mask)}, {6, INPUT_DESC(real_shift)}, {7, INPUT_DESC(padding_mask)},
};
ATTR_MAP(FlashAttentionScore) = {
  {"scale_value", ATTR_DESC(scale_value, AnyTraits<float>())},
  {"keep_prob", ATTR_DESC(keep_prob, AnyTraits<float>())},
  {"pre_tockens", ATTR_DESC(pre_tockens, AnyTraits<int64_t>())},
  {"next_tockens", ATTR_DESC(next_tockens, AnyTraits<int64_t>())},
  {"head_num", ATTR_DESC(head_num, AnyTraits<int64_t>())},
  {"is_flash", ATTR_DESC(is_flash, AnyTraits<bool>())},
  {"input_layout", ATTR_DESC(input_layout, AnyTraits<std::string>())},
};
OUTPUT_MAP(FlashAttentionScore) = {{0, OUTPUT_DESC(attention_out)},
                                   {1, OUTPUT_DESC(softmax_max)},
                                   {2, OUTPUT_DESC(softmax_sum)},
                                   {3, OUTPUT_DESC(softmax_out)}};
REG_ADPT_DESC(FlashAttentionScore, kNameFlashAttentionScore, ADPT_DESC(FlashAttentionScore))

// FlashAttentionScoreGrad
INPUT_MAP(FlashAttentionScoreGrad) = {
  {1, INPUT_DESC(query)},        {2, INPUT_DESC(key)},          {3, INPUT_DESC(value)},
  {4, INPUT_DESC(atten_mask)},   {5, INPUT_DESC(drop_mask)},    {6, INPUT_DESC(pse_shift)},
  {7, INPUT_DESC(padding_mask)}, {8, INPUT_DESC(attention_in)}, {9, INPUT_DESC(softmax_max)},
  {10, INPUT_DESC(softmax_sum)}, {11, INPUT_DESC(softmax_in)},  {12, INPUT_DESC(dy)}};
ATTR_MAP(FlashAttentionScoreGrad) = {
  {"scale_value", ATTR_DESC(scale_value, AnyTraits<float>())},
  {"keep_prob", ATTR_DESC(keep_prob, AnyTraits<float>())},
  {"pre_tockens", ATTR_DESC(pre_tockens, AnyTraits<int64_t>())},
  {"next_tockens", ATTR_DESC(next_tockens, AnyTraits<int64_t>())},
  {"head_num", ATTR_DESC(head_num, AnyTraits<int64_t>())},
  {"is_flash", ATTR_DESC(is_flash, AnyTraits<bool>())},
  {"input_layout", ATTR_DESC(input_layout, AnyTraits<std::string>())},
};
OUTPUT_MAP(FlashAttentionScoreGrad) = {
  {0, OUTPUT_DESC(dq)}, {1, OUTPUT_DESC(dk)}, {2, OUTPUT_DESC(dv)}, {3, OUTPUT_DESC(dpse)}};
REG_ADPT_DESC(FlashAttentionScoreGrad, kNameFlashAttentionScoreGrad, ADPT_DESC(FlashAttentionScoreGrad))
}  // namespace mindspore::transform
