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
#include "ops/ops_func_impl/unstack.h"
#include "ops/op_utils.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
struct UnstackParams {
  UnstackParams(const ShapeVector &input_shape, const TypePtr &input_type, const ValuePtr &axis,
                const ShapeArray &output_shapes, const TypePtr &output_type, bool output_is_dynamic_len = false)
      : x_shape(input_shape),
        x_type(input_type),
        axis_value(axis),
        out_shapes(output_shapes),
        out_type(output_type),
        out_dynamic_len(output_is_dynamic_len) {}

  ShapeVector x_shape;
  TypePtr x_type;
  ValuePtr axis_value;
  ShapeArray out_shapes;
  TypePtr out_type;
  bool out_dynamic_len;
};

class TestUnstack : public TestOps, public testing::WithParamInterface<UnstackParams> {};

TEST_P(TestUnstack, dyn_shape) {
  const auto &param = GetParam();

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);
  auto axis = std::make_shared<abstract::AbstractScalar>(param.axis_value, kInt64);
  ASSERT_NE(axis, nullptr);

  if (!param.out_dynamic_len && !IsValueKnown(param.axis_value) && !IsDynamic(param.x_shape)) {
    abstract::BaseShapePtrList output_shapes;
    TypePtrList output_types;
    output_shapes.reserve(param.out_shapes.size());
    for (auto output_shape : param.out_shapes) {
      auto out = std::make_shared<abstract::TensorShape>(output_shape);
      ASSERT_NE(out, nullptr);
      output_shapes.push_back(out);
      auto type = std::make_shared<TensorType>(param.out_type);
      output_types.push_back(type);
    }
    auto expect_shape = std::make_shared<abstract::TupleShape>(output_shapes);
    auto expect_type = std::make_shared<Tuple>(output_types);
    DoFuncImplInferAndCompare<UnstackFuncImpl>("Unstack", abstract::AbstractBasePtrList{x, axis}, expect_shape,
                                               expect_type);
  } else {
    auto key_element = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shapes[0]);
    auto expect_abs = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{key_element});
    ASSERT_NE(expect_abs, nullptr);
    expect_abs->CheckAndConvertToDynamicLenSequence();
    // FUTURE_DO(tronzhang): Call InferAbstract and compare here!
  }
}

INSTANTIATE_TEST_CASE_P(
  TestUnstackGroup, TestUnstack,
  testing::Values(UnstackParams{{2, 3, 4}, kFloat32, CreatePyInt(-2), {{2, 4}, {2, 4}, {2, 4}}, kFloat32},
                  UnstackParams{{3}, kFloat32, CreatePyInt(0), {{}, {}, {}}, kFloat32},
                  UnstackParams{{-1, 3, 4}, kFloat32, CreatePyInt(-2), {{-1, 4}, {-1, 4}, {-1, 4}}, kFloat32},
                  UnstackParams{{2, -1, 4}, kFloat32, CreatePyInt(1), {{2, 4}}, kFloat32, true},
                  UnstackParams{{-2}, kFloat32, CreatePyInt(1), {{-2}}, kFloat32, true},
                  UnstackParams{{-2}, kFloat32, kValueAny, {{-2}}, kFloat32, true},
                  UnstackParams{{2, 3, 4}, kFloat32, kValueAny, {{-1, -1}}, kFloat32, true},
                  UnstackParams{{2, -1, 4}, kFloat32, kValueAny, {{-1, -1}}, kFloat32, true}));
}  // namespace mindspore::ops
