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

#ifndef MINDSPORE_CORE_OPS_COMPRESS_ATTENTION_H_
#define MINDSPORE_CORE_OPS_COMPRESS_ATTENTION_H_

#include <memory>
#include <vector>
#include "ops/base_operator.h"
#include "mindspore/core/ops/op_def/nn_op_name.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCompressAttention = "CompressAttention";

class MIND_API CompressAttention : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(CompressAttention);
  CompressAttention() : BaseOperator(kNameCompressAttention) {}
  void Init(const float scale_factor = 1.0, const float compress_ratio = 0.5, 
            const int64_t head_num = 8, const int64_t seq_len = 512, 
            const int64_t hidden_size = 768);
  void set_scale_factor(const float scale_factor);
  void set_compress_ratio(const float compress_ratio);
  void set_head_num(const int64_t head_num);
  void set_seq_len(const int64_t seq_len);
  void set_hidden_size(const int64_t hidden_size);
  float get_scale_factor() const;
  float get_compress_ratio() const;
  int64_t get_head_num() const;
  int64_t get_seq_len() const;
  int64_t get_hidden_size() const;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_COMPRESS_ATTENTION_H_
