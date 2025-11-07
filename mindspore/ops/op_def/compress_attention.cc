/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "ops/op_def/compress_attention.h"
#include "mindspore/core/ops/op_def/nn_op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
MIND_API_IMPL(CompressAttention, BaseOperator);

void CompressAttention::Init(const float scale_factor, const float compress_ratio, 
                            const int64_t head_num, const int64_t seq_len, 
                            const int64_t hidden_size) {
  this->set_scale_factor(scale_factor);
  this->set_compress_ratio(compress_ratio);
  this->set_head_num(head_num);
  this->set_seq_len(seq_len);
  this->set_hidden_size(hidden_size);
}

void CompressAttention::set_scale_factor(const float scale_factor) {
  (void)this->AddAttr("scale_factor", api::MakeValue(scale_factor));
}

void CompressAttention::set_compress_ratio(const float compress_ratio) {
  (void)this->AddAttr("compress_ratio", api::MakeValue(compress_ratio));
}

void CompressAttention::set_head_num(const int64_t head_num) {
  (void)this->AddAttr("head_num", api::MakeValue(head_num));
}

void CompressAttention::set_seq_len(const int64_t seq_len) {
  (void)this->AddAttr("seq_len", api::MakeValue(seq_len));
}

void CompressAttention::set_hidden_size(const int64_t hidden_size) {
  (void)this->AddAttr("hidden_size", api::MakeValue(hidden_size));
}

float CompressAttention::get_scale_factor() const {
  auto value_ptr = this->GetAttr("scale_factor");
  return GetValue<float>(value_ptr);
}

float CompressAttention::get_compress_ratio() const {
  auto value_ptr = this->GetAttr("compress_ratio");
  return GetValue<float>(value_ptr);
}

int64_t CompressAttention::get_head_num() const {
  auto value_ptr = this->GetAttr("head_num");
  return GetValue<int64_t>(value_ptr);
}

int64_t CompressAttention::get_seq_len() const {
  auto value_ptr = this->GetAttr("seq_len");
  return GetValue<int64_t>(value_ptr);
}

int64_t CompressAttention::get_hidden_size() const {
  auto value_ptr = this->GetAttr("hidden_size");
  return GetValue<int64_t>(value_ptr);
}
}  // namespace ops
}  // namespace mindspore
