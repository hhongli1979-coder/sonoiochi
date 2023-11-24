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

#include "ops/infer_type_func.h"
#include "ops/op_def.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {

TypePtr InferTypeByRelation(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args,
                            const InferTypeRelation &itr) {
  if (itr.class_ == IT_INHERIT) {
    return input_args[itr.value_.index_]->GetType()->Clone();
  }

  if (itr.class_ == IT_FIXED) {
    if (itr.value_.fixed_type_ == FIXED_INT32) {
      return std::make_shared<TensorType>(kInt32);
    } else if (itr.value_.fixed_type_ == FIXED_INT64) {
      return std::make_shared<TensorType>(kInt64);
    }

    MS_LOG(EXCEPTION) << "For [" << primitive->name() << "], got invalid fixed_type: " << itr.value_.fixed_type_ << ".";
  }

  if (itr.class_ == IT_PARAMETERIZE) {
    auto dtype_ptr = GetScalarValue<int64_t>(input_args[itr.value_.index_]->GetValue());
    if (!dtype_ptr.has_value()) {
      MS_LOG(EXCEPTION) << "For " << primitive->name() << ", the " << itr.value_.index_
                        << "' input must be a constant!";
    }
    auto type = TypeIdToType(static_cast<TypeId>(dtype_ptr.value()));
    return std::make_shared<TensorType>(type);
  }

  MS_LOG(EXCEPTION) << "For [" << primitive->name() << "], got invalid infer type class: " << itr.class_ << ".";
}

TypePtr OpCommInferType(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args,
                        const std::vector<InferTypeRelation> &itrs) {
  MS_EXCEPTION_IF_CHECK_FAIL(itrs.size() > 0,
                             "For [" + primitive->name() + ", the number of InferTypeRelation must be greater than 0!");
  MS_LOG(ERROR) << "AABBCC";
  if (itrs.size() == 1) {
    return InferTypeByRelation(primitive, input_args, itrs[0]);
  }

  std::vector<TypePtr> types;
  for (const auto &itr : itrs) {
    auto type = InferTypeByRelation(primitive, input_args, itr);
    types.emplace_back(type);
  }
  return std::make_shared<Tuple>(types);
}

TypePtr OpLegacyInferType(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args,
                          const std::vector<InferTypeRelation> &) {
  auto op_def = GetOpDef(primitive->name());
  if (op_def == nullptr) {
    return nullptr;
  }

  return op_def->func_impl_.InferType(primitive, input_args);
}

TypePtr InferTypeRaiseError(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &,
                            const std::vector<InferTypeRelation> &) {
  MS_LOG(EXCEPTION) << "For [" << primitive->name() << "], the InferType is not defined!";
}
}  // namespace ops
}  // namespace mindspore
