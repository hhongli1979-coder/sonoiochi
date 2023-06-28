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

#ifndef MINDSPORE_CORE_OPS_ATTENTION_QKV_FUSION_H_
#define MINDSPORE_CORE_OPS_ATTENTION_QKV_FUSION_H_
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore::ops {
constexpr auto kNameAttentionQKVFusion = "AttentionQKVFusion";
/// \brief Define AttentionQKVFusion operator prototype.
class MIND_API AttentionQKVFusion : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(AttentionQKVFusion);
  /// \brief Constructor.
  AttentionQKVFusion() : BaseOperator(kNameAttentionQKVFusion) { InitIOName({"x1, x2, bias"}, {"y"}); }

  void Init(bool transpose_a, bool transpose_b);
  void set_transpose_a(const bool transpose);
  bool get_transpose_a() const;
  void set_transpose_b(const bool transpose);
  bool get_transpose_b() const;
};
abstract::AbstractBasePtr AttentionQKVFusionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                  const std::vector<abstract::AbstractBasePtr> &input_args);
using PrimAttentionQKVFusion = std::shared_ptr<AttentionQKVFusion>;
}  // namespace mindspore::ops

#endif
