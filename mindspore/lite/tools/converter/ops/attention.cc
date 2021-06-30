
/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include <memory>

#include "tools/converter/ops/attention.h"
#include "ops/op_utils.h"

namespace mindspore::ops {
void Attention::Init(const int64_t batch, const int64_t number_heads, int64_t size_per_head, int64_t from_seq_len,
                     const int64_t to_seq_len, bool has_mask, ActivationType q_act, ActivationType k_act,
                     ActivationType v_act) {
  this->set_batch(batch);
  this->set_num_heads(number_heads);
  this->set_size_per_head(size_per_head);
  this->set_from_seq_len(from_seq_len);
  this->set_to_seq_len(to_seq_len);
  this->set_has_mask(has_mask);
  this->set_q_act_type(q_act);
  this->set_k_act_type(k_act);
  this->set_v_act_type(v_act);
}
void Attention::set_batch(const int64_t batch) { this->AddAttr(kBatchDim, MakeValue(batch)); }
void Attention::set_num_heads(const int64_t num_heads) { this->AddAttr(kNumHeads, MakeValue(num_heads)); }
void Attention::set_size_per_head(const int64_t size_per_head) {
  this->AddAttr(kSizePerHead, MakeValue(size_per_head));
}
void Attention::set_from_seq_len(const int64_t from_seq_len) { this->AddAttr(kFromSeqLen, MakeValue(from_seq_len)); }
void Attention::set_to_seq_len(const int64_t to_seq_len) { this->AddAttr(kToSeqLen, MakeValue(to_seq_len)); }
void Attention::set_has_mask(const bool has_mask) { this->AddAttr(kHasMask, MakeValue(has_mask)); }
void Attention::set_q_act_type(const ActivationType &activation_type) {
  this->AddAttr(kQActivationType, MakeValue(int64_t(activation_type)));
}
void Attention::set_k_act_type(const ActivationType &activation_type) {
  this->AddAttr(kKActivationType, MakeValue(int64_t(activation_type)));
}
void Attention::set_v_act_type(const ActivationType &activation_type) {
  this->AddAttr(kVActivationType, MakeValue(int64_t(activation_type)));
}
int64_t Attention::get_batch() const {
  auto value_ptr = this->GetAttr(kBatchDim);
  return GetValue<int64_t>(value_ptr);
}
int64_t Attention::get_num_heads() const {
  auto value_ptr = this->GetAttr(kNumHeads);
  return GetValue<int64_t>(value_ptr);
}
int64_t Attention::get_size_per_head() const {
  auto value_ptr = this->GetAttr(kSizePerHead);
  return GetValue<int64_t>(value_ptr);
}
int64_t Attention::get_from_seq_len() const {
  auto value_ptr = this->GetAttr(kFromSeqLen);
  return GetValue<int64_t>(value_ptr);
}
int64_t Attention::get_to_seq_len() const {
  auto value_ptr = this->GetAttr(kToSeqLen);
  return GetValue<int64_t>(value_ptr);
}
bool Attention::get_has_mask() const {
  auto value_ptr = this->GetAttr(kHasMask);
  return GetValue<bool>(value_ptr);
}
ActivationType Attention::get_q_act_type() const {
  auto value_ptr = this->GetAttr(kQActivationType);
  return ActivationType(GetValue<int64_t>(value_ptr));
}
ActivationType Attention::get_k_act_type() const {
  auto value_ptr = this->GetAttr(kKActivationType);
  return ActivationType(GetValue<int64_t>(value_ptr));
}
ActivationType Attention::get_v_act_type() const {
  auto value_ptr = this->GetAttr(kVActivationType);
  return ActivationType(GetValue<int64_t>(value_ptr));
}

REGISTER_PRIMITIVE_C(kNameAttention, Attention);
}  // namespace mindspore::ops
