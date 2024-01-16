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
#include <vector>
#include <string>
namespace mindspore::transform {
// BlendFaceBgPartOne
INPUT_MAP(BlendFaceBgPartOne) = {{1, INPUT_DESC(face_img)}, {2, INPUT_DESC(face_rect)}, {3, INPUT_DESC(face_mask)},
                                 {4, INPUT_DESC(acc_face)}, {5, INPUT_DESC(acc_mask)},  {6, INPUT_DESC(max_mask)}};
ATTR_MAP(BlendFaceBgPartOne) = EMPTY_ATTR_MAP;
OUTPUT_MAP(BlendFaceBgPartOne) = {{0, OUTPUT_DESC(acc_face)}, {1, OUTPUT_DESC(acc_mask)}, {2, OUTPUT_DESC(max_mask)}};
REG_ADPT_DESC(BlendFaceBgPartOne, kNameBlendFaceBgPartOne, ADPT_DESC(BlendFaceBgPartOne))

// FusedInferAttentionScore
INPUT_MAP(FusedInferAttentionScore) = {
  {1, INPUT_DESC(query)},
  {4, INPUT_DESC(pse_shift)},
  {5, INPUT_DESC(atten_mask)},
  {6, INPUT_DESC(actual_seq_lengths)},
  {7, INPUT_DESC(actual_seq_lengths_kv)},
  {8, INPUT_DESC(dequant_scale1)},
  {9, INPUT_DESC(quant_scale1)},
  {10, INPUT_DESC(dequant_scale2)},
  {11, INPUT_DESC(quant_scale2)},
  {12, INPUT_DESC(quant_offset2)},
  {13, INPUT_DESC(antiquant_scale)},
  {14, INPUT_DESC(antiquant_offset)},
  {15, INPUT_DESC(block_table)}};
DYN_INPUT_MAP(FusedInferAttentionScore) = {{2, DYN_INPUT_DESC(key)}, {3, DYN_INPUT_DESC(value)}};
ATTR_MAP(FusedInferAttentionScore) = {
  {"num_heads", ATTR_DESC(num_heads, AnyTraits<int64_t>())},
  {"scale", ATTR_DESC(scale, AnyTraits<float>())},
  {"pre_tokens", ATTR_DESC(pre_tokens, AnyTraits<int64_t>())},
  {"next_tokens", ATTR_DESC(next_tokens, AnyTraits<int64_t>())},
  {"input_layout", ATTR_DESC(input_layout, AnyTraits<std::string>())},
  {"num_key_value_heads", ATTR_DESC(num_key_value_heads, AnyTraits<int64_t>())},
  {"sparse_mode", ATTR_DESC(sparse_mode, AnyTraits<int64_t>())},
  {"inner_precise", ATTR_DESC(inner_precise, AnyTraits<int64_t>())},
  {"block_size", ATTR_DESC(block_size, AnyTraits<int64_t>())}};
OUTPUT_MAP(FusedInferAttentionScore) = {{0, OUTPUT_DESC(attention_out)}};
REG_ADPT_DESC(FusedInferAttentionScore, "FusedInferAttentionScore", ADPT_DESC(FusedInferAttentionScore))
}  // namespace mindspore::transform
