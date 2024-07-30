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

#include <memory>
#include <vector>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "base/base.h"
#include "common/common_test.h"
#include "ir/dtype/number.h"
#include "ir/dtype/type.h"
#include "ir/named.h"
#include "ir/primitive.h"
#include "mindapi/base/type_id.h"
#include "ops/auto_generate/gen_ops_name.h"
#include "ops/ops_func_impl/softmax_ext.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "tests/ut/cpp/ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct SoftmaxExtParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ValuePtr dim;
  ValuePtr dtype;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestSoftmaxExt : public TestOps, public testing::WithParamInterface<SoftmaxExtParams> {};

TEST_P(TestSoftmaxExt, dyn_shape) {
  const auto &param = GetParam();
  auto x_abs = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto dim_abs = param.dim->ToAbstract();
  auto dtype_abs = param.dtype->ToAbstract();
  ASSERT_NE(x_abs, nullptr);
  ASSERT_NE(dim_abs, nullptr);
  ASSERT_NE(dtype_abs, nullptr);

  auto prim = std::make_shared<Primitive>(kNameSoftmaxExt);
  auto infer_impl = std::make_shared<SoftmaxExtFuncImpl>();

  auto out_shape = infer_impl->InferShape(prim, {x_abs, dim_abs, dtype_abs});
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.out_shape, param.out_type);
  ShapeCompare(out_shape, expect_shape);

  auto out_type = infer_impl->InferType(prim, {x_abs, dim_abs, dtype_abs});
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  ASSERT_TRUE(out_type, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestSoftmaxExt, TestSoftmaxExt,
  testing::Values(
    SoftmaxExtParams{ShapeVector{2, 4, 8}, kFloat16, CreatePyInt(1), kNone, ShapeVector{2, 4, 8}, kFloat16},
    SoftmaxExtParams{ShapeVector{2, 4, 8}, kFloat32, CreateScalar(kValueAny), kNone, ShapeVector{2, 4, 8}, kFloat32},

    SoftmaxExtParams{ShapeVector{2, 4, 8}, kFloat16, CreatePyInt(1), CreatePyInt(kNumberTypeFloat32),
                     ShapeVector{2, 4, 8}, kFloat32},
    SoftmaxExtParams{ShapeVector{2, 4, 8}, kFloat32, CreateScalar(kValueAny), CreatePyInt(kNumberTypeFloat64),
                     ShapeVector{2, 4, 8}, kFloat64},

    SoftmaxExtParams{ShapeVector{-1, 2, -1}, kFloat16, CreatePyInt(1), kNone, ShapeVector{-1, 2, -1}, kFloat16},
    SoftmaxExtParams{ShapeVector{-1, 2, -1}, kFloat32, CreateScalar(kValueAny), kNone, ShapeVector{-1, 2, -1},
                     kFloat32},

    SoftmaxExtParams{ShapeVector{-1, 2, -1}, kFloat16, CreatePyInt(1), CreatePyInt(kNumberTypeFloat32),
                     ShapeVector{-1, 2, -1}, kFloat32},
    SoftmaxExtParams{ShapeVector{-1, 2, -1}, kFloat32, CreateScalar(kValueAny), CreatePyInt(kNumberTypeFloat64),
                     ShapeVector{-1, 2, -1}, kFloat64},

    SoftmaxExtParams{ShapeVector{-2}, kFloat16, CreatePyInt(1), kNone, ShapeVector{-2}, kFloat16},
    SoftmaxExtParams{ShapeVector{-2}, kFloat32, CreateScalar(kValueAny), kNone, ShapeVector{-2}, kFloat32},

    SoftmaxExtParams{ShapeVector{-2}, kFloat64, CreatePyInt(1), CreatePyInt(kNumberTypeFloat32), ShapeVector{-2},
                     kFloat32},
    SoftmaxExtParams{ShapeVector{-2}, kFloat32, CreateScalar(kValueAny), CreatePyInt(kNumberTypeFloat64),
                     ShapeVector{-2}, kFloat64}));
}  // namespace ops
}  // namespace mindspore
