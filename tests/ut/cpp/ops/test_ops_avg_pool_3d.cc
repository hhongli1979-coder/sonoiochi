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

#include <vector>
#include <memory>

#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/op_name.h"
#include "ops/ops_func_impl/avg_pool_3d.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct AvgPool3DShape {
  ShapeVector x_shape;
  ValuePtr kernel_size;
  ValuePtr strides;
  ValuePtr pad_mode;
  ValuePtr pad_list;
  ValuePtr ceil_mode;
  ShapeVector out_shape;
};

struct AvgPool3DDType {
  TypePtr x_dtype;
  TypePtr out_dtype;
};

class TestAvgPool3D : public TestOps, public testing::WithParamInterface<std::tuple<AvgPool3DShape, AvgPool3DDType>> {};

TEST_P(TestAvgPool3D, dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());
  auto avg_pool3d_func_impl = std::make_shared<AvgPool3DFuncImpl>();
  auto prim = std::make_shared<Primitive>("AvgPool3D");

  auto x_shape = std::make_shared<abstract::AbstractTensor>(dtype_param.x_dtype, shape_param.x_shape);
  ASSERT_NE(x_shape, nullptr);
  auto kernel_size = shape_param.kernel_size->ToAbstract();
  ASSERT_NE(kernel_size, nullptr);
  auto strides = shape_param.strides->ToAbstract();
  ASSERT_NE(strides, nullptr);
  auto pad_mode = shape_param.pad_mode->ToAbstract();
  ASSERT_NE(pad_mode, nullptr);
  auto pad_list = shape_param.pad_list->ToAbstract();
  ASSERT_NE(pad_list, nullptr);
  auto ceil_mode = shape_param.ceil_mode->ToAbstract();
  ASSERT_NE(ceil_mode, nullptr);

  auto expect_shape = std::make_shared<abstract::Shape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_dtype);

  auto infer_shape =
    avg_pool3d_func_impl->InferShape(prim, {x_shape, kernel_size, strides, pad_mode, pad_list, ceil_mode});
  ASSERT_NE(infer_shape, nullptr);
  ASSERT_TRUE(*infer_shape == *expect_shape);
  auto infer_dtype =
    avg_pool3d_func_impl->InferType(prim, {x_shape, kernel_size, strides, pad_mode, pad_list, ceil_mode});
  ASSERT_NE(infer_dtype, nullptr);
  ASSERT_TRUE(*infer_dtype == *expect_dtype);
}

auto AvgPool3DDynTestCase = testing::ValuesIn({
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(0)),
                 CreateTuple({int64_t(1), int64_t(1), int64_t(1), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(true),
                 {1, 3, 6, 6, 6}},
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(0)),
                 CreateTuple({kValueAny, kValueAny, kValueAny, kValueAny, kValueAny, kValueAny}),
                 CreateScalar(true),
                 {1, 3, -1, -1, -1}},
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(1)),
                 CreateTuple({int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0)}),
                 CreateScalar(true),
                 {1, 3, 5, 5, 5}},
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(2)),
                 CreateTuple({int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0)}),
                 CreateScalar(true),
                 {1, 3, 4, 4, 4}},
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(2)),
                 CreateTuple({int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0)}),
                 CreateScalar(false),
                 {1, 3, 4, 4, 4}},
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), kValueAny, kValueAny, kValueAny}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(2)),
                 CreateTuple({int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0)}),
                 CreateScalar(false),
                 {1, 3, -1, -1, -1}},
  AvgPool3DShape{{1, 3, 5, 5, 5},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), kValueAny, kValueAny, kValueAny}),
                 CreateScalar(int64_t(2)),
                 CreateTuple({int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0)}),
                 CreateScalar(false),
                 {1, 3, -1, -1, -1}},
  AvgPool3DShape{{-2},
                 CreateTuple({int64_t(1), int64_t(3), int64_t(2), int64_t(2), int64_t(2)}),
                 CreateTuple({int64_t(1), int64_t(3), int64_t(1), int64_t(1), int64_t(1)}),
                 CreateScalar(int64_t(2)),
                 CreateTuple({int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0), int64_t(0)}),
                 CreateScalar(false),
                 {-2}},
});

auto AvgPool3DDTypeTestCase = testing::ValuesIn({
  AvgPool3DDType{kFloat16, kFloat16},
  AvgPool3DDType{kFloat32, kFloat32},
  AvgPool3DDType{kFloat64, kFloat64},
});

INSTANTIATE_TEST_CASE_P(TestAvgPool3DGroup, TestAvgPool3D,
                        testing::Combine(AvgPool3DDynTestCase, AvgPool3DDTypeTestCase));
}  // namespace ops
}  // namespace mindspore
