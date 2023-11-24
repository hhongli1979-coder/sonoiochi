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

#ifndef MINDSPORE_CORE_OPS_INFER_TYPE_FUNC_H
#define MINDSPORE_CORE_OPS_INFER_TYPE_FUNC_H

#include "base/base.h"
#include "ops/base_operator.h"

namespace mindspore {
namespace ops {
enum INFER_TYPE_CLASS {
  IT_UNKNOWN = 0,
  IT_INHERIT,
  IT_FIXED,
  IT_PARAMETERIZE,
  IT_CUSTOM,
};

enum FIXED_TYPE {
  FIXED_INT64 = 0,
  FIXED_INT32,
  FIXED_INT8,
  FIXED_FLOAT32,
  FIXED_FLOAT16,
  FIXED_BOOL,
};

union RelationValue {
  FIXED_TYPE fixed_type_;
  size_t index_;
  size_t unused_;
};

struct InferTypeRelation {
  INFER_TYPE_CLASS class_;
  RelationValue value_;
  InferTypeRelation(INFER_TYPE_CLASS cls, size_t index) {
    class_ = cls;
    value_.index_ = index;
  }
  InferTypeRelation(INFER_TYPE_CLASS cls, FIXED_TYPE fixed_type) {
    class_ = cls;
    value_.fixed_type_ = fixed_type;
  }
};

using OpInferTypeFunc = std::function<TypePtr(const PrimitivePtr &, const std::vector<abstract::AbstractBasePtr> &,
                                              const std::vector<InferTypeRelation> &)>;

MS_CORE_API TypePtr OpCommInferType(const PrimitivePtr &, const std::vector<abstract::AbstractBasePtr> &,
                                    const std::vector<InferTypeRelation> &);
MS_CORE_API TypePtr OpLegacyInferType(const PrimitivePtr &, const std::vector<abstract::AbstractBasePtr> &,
                                      const std::vector<InferTypeRelation> &);
MS_CORE_API TypePtr InferTypeRaiseError(const PrimitivePtr &, const std::vector<abstract::AbstractBasePtr> &,
                                        const std::vector<InferTypeRelation> &);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_INFER_TYPE_FUNC_H
