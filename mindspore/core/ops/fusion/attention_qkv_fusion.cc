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

#include "ops/fusion/attention_qkv_fusion.h"
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore::ops {
void AttentionQKVFusion::Init(bool transpose_a, bool transpose_b) {
  this->set_transpose_a(transpose_a);
  this->set_transpose_b(transpose_b);
}

void AttentionQKVFusion::set_transpose_a(const bool transpose) {
  (void)this->AddAttr(kTransposeA, api::MakeValue(transpose));
}

bool AttentionQKVFusion::get_transpose_a() const {
  auto transpose = GetAttr(kTransposeA);
  MS_EXCEPTION_IF_NULL(transpose);
  return GetValue<bool>(transpose);
}

void AttentionQKVFusion::set_transpose_b(const bool transpose) {
  (void)this->AddAttr(kTransposeB, api::MakeValue(transpose));
}

bool AttentionQKVFusion::get_transpose_b() const {
  auto transpose = GetAttr(kTransposeB);
  MS_EXCEPTION_IF_NULL(transpose);
  return GetValue<bool>(transpose);
}

MIND_API_OPERATOR_IMPL(AttentionQKVFusion, BaseOperator);
abstract::AbstractBasePtr AttentionQKVFusionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                  const std::vector<abstract::AbstractBasePtr> &input_args) {
  return nullptr;
}
}  // namespace mindspore::ops
