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
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/dropout.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DropoutParams{
    ShapeVector x_shape;
    TypePtr x_type;
    ValuePtr keep_prob;
    ValuePtr seed0;
    ValuePtr seed1;
    ShapeVector output_shape;
    TypePtr output_type;
    ShapeVector mask_shape;
    TypePtr mask_type;
};

class TestDropout : public TestOps, public testing::WithParamInterface<DropoutParams> {};

TEST_P(TestDropout, dropout_dyn_shape) {
    const auto &param = GetParam();
    auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
    auto keep_prob = param.keep_prob->ToAbstract();
    auto seed0 = param.seed0->ToAbstract();
    auto seed1 = param.seed1->ToAbstract();
    auto output_shape_ = std::make_shared<abstract::Shape>(param.output_shape);
    auto mask_shape_ = std::make_shared<abstract::Shape>(param.mask_shape);
    auto expect_shape =
      std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{output_shape_, mask_shape_});
    auto expect_type = std::make_shared<Tuple>(std::vector<TypePtr>{std::make_shared<TensorType>(param.output_type),
                                                                    std::make_shared<TensorType>(param.mask_type)});
    ASSERT_NE(x, nullptr);
    ASSERT_NE(keep_prob, nullptr);
    ASSERT_NE(seed0, nullptr);
    ASSERT_NE(seed1, nullptr);
    ASSERT_NE(output_shape_, nullptr);
    ASSERT_NE(mask_shape_, nullptr);
    ASSERT_NE(expect_shape, nullptr);
    ASSERT_NE(expect_type, nullptr);

    DropoutFuncImpl dropout_func_impl;
    auto prim = std::make_shared<Primitive>("Dropout");

    auto out_shape = dropout_func_impl.InferShape(prim, {x, keep_prob, seed0, seed1});
    ASSERT_NE(out_shape, nullptr);
    std::cout << "out_shape=========: " << out_shape->ToString() << "\n";
    std::cout << "expect_shape==========: " << expect_shape->ToString() << "\n";
    ASSERT_TRUE(*out_shape == *expect_shape);
    auto out_type = dropout_func_impl.InferType(prim, {x, keep_prob, seed0, seed1});
    ASSERT_NE(out_type, nullptr);
    std::cout << "out_type=========: " << out_type->ToString() << "\n";
    std::cout << "expect_type==========: " << expect_type->ToString() << "\n";
    ASSERT_TRUE(*out_type == *expect_type);
}

INSTANTIATE_TEST_CASE_P(TestDropout, TestDropout,
                        testing::Values(DropoutParams{{2, 3},
                                                      kFloat32,
                                                      CreateScalar<double>(0.5),
                                                      CreateScalar<int64_t>(2),
                                                      CreateScalar<int64_t>(1),
                                                      {2, 3},
                                                      kFloat32,
                                                      {2, 3},
                                                      kFloat32},
                                        DropoutParams{{2, 3, 4},
                                                      kFloat64,
                                                      CreateScalar<double>(0.1),
                                                      CreateScalar<int64_t>(1),
                                                      CreateScalar<int64_t>(2),
                                                      {2, 3, 4},
                                                      kFloat64,
                                                      {2, 3, 4},
                                                      kFloat64},
                                        DropoutParams{{-1, 3},
                                                      kFloat32,
                                                      CreateScalar<double>(0.5),
                                                      CreateScalar<int64_t>(2),
                                                      CreateScalar<int64_t>(1),
                                                      {-1, 3},
                                                      kFloat32,
                                                      {-1, 3},
                                                      kFloat32},
                                        DropoutParams{{-1, 3, 4},
                                                      kFloat64,
                                                      CreateScalar<double>(0.1),
                                                      CreateScalar<int64_t>(1),
                                                      CreateScalar<int64_t>(2),
                                                      {-1, 3, 4},
                                                      kFloat64,
                                                      {-1, 3, 4},
                                                      kFloat64},
                                        DropoutParams{{-2},
                                                      kFloat32,
                                                      CreateScalar<double>(0.5),
                                                      CreateScalar<int64_t>(2),
                                                      CreateScalar<int64_t>(1),
                                                      {-2},
                                                      kFloat32,
                                                      {-2},
                                                      kFloat32}));

}  // namespace ops
}  // namespace mindspore
