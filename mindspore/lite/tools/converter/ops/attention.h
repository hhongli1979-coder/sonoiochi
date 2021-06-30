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
#ifndef LITE_MINDSPORE_LITE_TOOLS_CONVERTER_OPS_ATTENTION_H_
#define LITE_MINDSPORE_LITE_TOOLS_CONVERTER_OPS_ATTENTION_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
constexpr auto kNameAttention = "Attention";
class Attention : public PrimitiveC {
 public:
  Attention() : PrimitiveC(kNameAttention) {
    InitIOName(
      {"q", "k", "v", "weight_q", "weight_k", "weight_v", "weight_o", "bias_q", "bias_k", "bias_v", "bias_o", "mask"},
      {"output"});
  }
  ~Attention() override = default;
  MS_DECLARE_PARENT(Attention, PrimitiveC);
  void Init(int64_t batch = 1, int64_t number_heads = 1, int64_t size_per_head = 512, int64_t from_seq_len = -1,
            int64_t to_seq_len = 1, bool has_mask = false, ActivationType q_act = ActivationType::NO_ACTIVATION,
            ActivationType k_act = ActivationType::NO_ACTIVATION, ActivationType v_act = ActivationType::NO_ACTIVATION);
  void set_batch(int64_t batch);
  void set_num_heads(int64_t num_heads);
  void set_size_per_head(int64_t size_per_head);
  void set_from_seq_len(int64_t from_seq_len);
  void set_to_seq_len(int64_t to_seq_len);
  void set_has_mask(bool has_mask);
  // activation type only support NO_ACTIVATION now
  void set_q_act_type(const ActivationType &activation_type);
  void set_k_act_type(const ActivationType &activation_type);
  void set_v_act_type(const ActivationType &activation_type);
  int64_t get_batch() const;
  int64_t get_num_heads() const;
  int64_t get_size_per_head() const;
  int64_t get_from_seq_len() const;
  int64_t get_to_seq_len() const;
  bool get_has_mask() const;
  ActivationType get_q_act_type() const;
  ActivationType get_k_act_type() const;
  ActivationType get_v_act_type() const;
};
}  // namespace ops
}  // namespace mindspore
#endif  // LITE_MINDSPORE_LITE_TOOLS_CONVERTER_OPS_ATTENTION_H_
