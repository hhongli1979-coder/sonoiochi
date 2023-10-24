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

#include "transform/graph_ir/op_declare/transform_fusion_ops_declare.h"
#include <vector>
#include <string>
#include "ops/fusion/flash_attention.h"

namespace mindspore::transform {
INPUT_MAP(Scatter) = {{1, INPUT_DESC(var)}, {3, INPUT_DESC(indices)}, {2, INPUT_DESC(updates)}};
ATTR_MAP(Scatter) = {{"axis", ATTR_DESC(axis, AnyTraits<int64_t>())},
                     {"reduce", ATTR_DESC(reduce, AnyTraits<std::string>())}};
OUTPUT_MAP(Scatter) = {{0, OUTPUT_DESC(var)}};
REG_ADPT_DESC(Scatter, "KVCacheMgr", ADPT_DESC(Scatter))

// FlashAttention
INPUT_MAP(FlashAttention) = {
  {1, INPUT_DESC(q)}, {2, INPUT_DESC(k)}, {3, INPUT_DESC(v)}, {4, INPUT_DESC(attention_mask)}};
ATTR_MAP(FlashAttention) = EMPTY_ATTR_MAP;
OUTPUT_MAP(FlashAttention) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(FlashAttention, ops::kNameFlashAttention, ADPT_DESC(FlashAttention))

// MoeFFN
INPUT_MAP(MoeFFN) = {{1, INPUT_DESC(x)},          {2, INPUT_DESC(expert_tokens)}, {3, INPUT_DESC(weight1)},
                     {4, INPUT_DESC(bias1)},      {5, INPUT_DESC(weight2)},       {6, INPUT_DESC(bias2)},
                     {7, INPUT_DESC(scale)},      {8, INPUT_DESC(offset)},        {9, INPUT_DESC(deq_scale1)},
                     {10, INPUT_DESC(deq_scale2)}};
ATTR_MAP(MoeFFN) = {{"activation", ATTR_DESC(activation, AnyTraits<string>())}};
OUTPUT_MAP(MoeFFN) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(MoeFFN, kNameMoeFFN, ADPT_DESC(MoeFFN))
}  // namespace mindspore::transform
