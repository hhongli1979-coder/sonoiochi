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

#include <memory>
#include <vector>
#include <algorithm>
#include "ops/ops_frontend_func_impl.h"
#include "ops/op_utils.h"
#include "utils/log_adapter.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
ValuePtr ListComparisonInferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                                  bool is_greater, bool is_equal) {
  auto name = primitive->name();
  constexpr size_t x_index = 0;
  constexpr size_t y_index = 1;
  auto x_abs = input_args[x_index];
  auto y_abs = input_args[y_index];
  if (!x_abs->isa<abstract::AbstractSequence>() && y_abs->isa<abstract::AbstractSequence>()) {
    MS_EXCEPTION(TypeError) << "For primitive '" << name << "', the input must be a list, "
                            << "but got: " << x_abs->ToString() << " and " << y_abs->ToString();
  }
  auto seq_x_abs = x_abs->cast<abstract::AbstractSequencePtr>();
  auto seq_y_abs = y_abs->cast<abstract::AbstractSequencePtr>();
  if (seq_x_abs->dynamic_len() || seq_y_abs->dynamic_len()) {
    return nullptr;
  }
  const auto &seq_x_elements = seq_x_abs->elements();
  const auto &seq_y_elements = seq_y_abs->elements();
  size_t x_len = seq_x_elements.size();
  size_t y_len = seq_y_elements.size();
  size_t max_len = std::max(x_len, y_len);

  for (size_t i = 0; i < max_len; ++i) {
    if (i >= x_len) {
      return MakeValue(!is_greater);
    }
    if (i >= y_len) {
      return MakeValue(is_greater);
    }
    auto x_element = seq_x_elements[i];
    auto y_element = seq_y_elements[i];
    if (x_element->GetType()->type_id() == kObjectTypeTensorType ||
        y_element->GetType()->type_id() == kObjectTypeTensorType) {
      MS_EXCEPTION(TypeError) << "For primitive '" << name << "', the input element must be scalar, but got "
                              << x_element->ToString() << " and " << y_element->ToString();
    }
    if (x_element->GetValue() == kValueAny || y_element->GetValue() == kValueAny) {
      return nullptr;
    }
    auto x = GetScalarCastValue<double>(name, x_element->GetValue());
    auto y = GetScalarCastValue<double>(name, y_element->GetValue());
    if (x > y) {
      return MakeValue(is_greater);
    } else if (x < y) {
      return MakeValue(!is_greater);
    }
  }
  return MakeValue(is_equal);
}

class ListEqualFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  // Do not override this interface if the op has no InferValue
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    constexpr size_t x_index = 0;
    constexpr size_t y_index = 1;
    auto x_abs = input_args[x_index];
    auto y_abs = input_args[y_index];
    auto seqx_abs = x_abs->cast<abstract::AbstractSequencePtr>();
    auto seqy_abs = y_abs->cast<abstract::AbstractSequencePtr>();
    if (seqx_abs->dynamic_len() || seqy_abs->dynamic_len() || seqx_abs->GetValue() == kValueAny ||
        seqy_abs->GetValue() == kValueAny) {
      return nullptr;
    }
    return MakeValue(*seqx_abs->GetValue() == *seqy_abs->GetValue());
  }
};

class ListGreaterEqualFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  // Do not override this interface if the op has no InferValue
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return ListComparisonInferValue(primitive, input_args, true, true);
  }
};

class ListGreaterThanFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  // Do not override this interface if the op has no InferValue
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return ListComparisonInferValue(primitive, input_args, true, false);
  }
};

class ListLessEqualFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  // Do not override this interface if the op has no InferValue
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return ListComparisonInferValue(primitive, input_args, false, true);
  }
};

class ListLessThanFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  // Do not override this interface if the op has no InferValue
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return ListComparisonInferValue(primitive, input_args, false, false);
  }
};

REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("ListEqual", ListEqualFrontendFuncImpl);
REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("ListGreaterEqual", ListGreaterEqualFrontendFuncImpl);
REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("ListGreaterThan", ListGreaterThanFrontendFuncImpl);
REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("ListLessEqual", ListLessEqualFrontendFuncImpl);
REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("ListLessThan", ListLessThanFrontendFuncImpl);
}  // namespace ops
}  // namespace mindspore
