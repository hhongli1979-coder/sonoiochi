/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "c_ops/range.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
void Range::set_d_type(const int64_t d_type) { this->AddAttr(kDType, MakeValue(d_type)); }

int64_t Range::get_d_type() const {
  auto value_ptr = GetAttr(kDType);
  return GetValue<int64_t>(value_ptr);
}

void Range::set_start(const int64_t start) { this->AddAttr(kStart, MakeValue(start)); }

int64_t Range::get_start() const {
  auto value_ptr = GetAttr(kStart);
  return GetValue<int64_t>(value_ptr);
}

void Range::set_limit(const int64_t limit) { this->AddAttr(kLimit, MakeValue(limit)); }

int64_t Range::get_limit() const {
  auto value_ptr = GetAttr(kLimit);
  return GetValue<int64_t>(value_ptr);
}

void Range::set_delta(const int64_t delta) { this->AddAttr(kDelta, MakeValue(delta)); }

int64_t Range::get_delta() const {
  auto value_ptr = GetAttr(kDelta);
  return GetValue<int64_t>(value_ptr);
}

void Range::Init(const int64_t d_type, const int64_t start, const int64_t limit, const int64_t delta) {
  this->set_d_type(d_type);
  this->set_start(start);
  this->set_limit(limit);
  this->set_delta(delta);
}

AbstractBasePtr RangeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim = primitive->cast<PrimRangePtr>();
  MS_EXCEPTION_IF_NULL(prim);
  int64_t start = prim->get_start();
  int64_t limit = prim->get_limit();
  int64_t delta = prim->get_delta();
  std::vector<int64_t> shape = {
    std::max(static_cast<int64_t>(std::ceil(LongToDouble(limit - start) / delta)), static_cast<int64_t>(0))};
  TypeId dtype = TypeId(prim->get_d_type());
  return std::make_shared<abstract::AbstractTensor>(TypeIdToType(dtype), std::make_shared<abstract::Shape>(shape));
}
REGISTER_PRIMITIVE_EVAL_IMPL(Range, prim::kPrimRange, RangeInfer);
REGISTER_PRIMITIVE_C(kNameRange, Range);
}  // namespace mindspore
