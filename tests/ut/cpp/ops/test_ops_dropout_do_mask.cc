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
#include "ops/ops_func_impl/dropout_do_mask.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DropoutDoMaskParams{
    ShapeVector x_shape;
    TypePtr x_type;
    ShapeVector mask_shape;
    TypePtr mask_type;
    ValuePtr keep_prob;
    ShapeVector output_shape;
    TypePtr output_type;
};

class TestDropoutDoMask : public TestOps, public testing::WithParamInterface<DropoutDoMaskParams> {};

TEST_P(TestDropoutDoMask, dropout_do_mask_dyn_shape) {
    const auto &param = GetParam();
    auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
    auto mask = std::make_shared<abstract::AbstractTensor>(param.mask_type, param.mask_shape);
    auto keep_prob = param.keep_prob->ToAbstract();
    auto expect_shape = std::make_shared<abstract::Shape>(param.output_shape);
    auto expect_type = std::make_shared<TensorType>(param.output_type);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(mask, nullptr);
    ASSERT_NE(keep_prob, nullptr);
    ASSERT_NE(expect_shape, nullptr);
    ASSERT_NE(expect_type, nullptr);

    DropoutDoMaskFuncImpl dropout_do_mask_func_impl;
    auto prim = std::make_shared<Primitive>("DropoutDoMask");

    auto out_shape = dropout_do_mask_func_impl.InferShape(prim, {x, mask, keep_prob});
    ASSERT_NE(out_shape, nullptr);
    std::cout << "out_shape=========: " << out_shape->ToString() << "\n";
    std::cout << "expect_shape==========: " << expect_shape->ToString() << "\n";
    ASSERT_TRUE(*out_shape == *expect_shape);
    auto out_type = dropout_do_mask_func_impl.InferType(prim, {x, mask, keep_prob});
    ASSERT_NE(out_type, nullptr);
    std::cout << "out_type=========: " << out_type->ToString() << "\n";
    std::cout << "expect_type==========: " << expect_type->ToString() << "\n";
    ASSERT_TRUE(*out_type == *expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestDropoutDoMask, TestDropoutDoMask,
  testing::Values(
    DropoutDoMaskParams{{2, 3, 4, 5, 6}, kFloat32, {96}, kUInt8, CreateScalar<double>(0.5), {2, 3, 4, 5, 6}, kFloat32},
    DropoutDoMaskParams{{2, 3, 4}, kFloat64, {16}, kUInt8, CreateScalar<double>(0.1), {2, 3, 4}, kFloat64},
    DropoutDoMaskParams{{-1, 3}, kFloat32, {-1}, kUInt8, CreateScalar<double>(0.5), {-1, 3}, kFloat32},
    DropoutDoMaskParams{{-1, 3, 4}, kFloat64, {-1}, kUInt8, CreateScalar<double>(0.1), {-1, 3, 4}, kFloat64},
    DropoutDoMaskParams{{-2}, kFloat32, {-2}, kUInt8, CreateScalar<double>(0.5), {-2}, kFloat32}));
}  // namespace ops
}  // namespace mindspore
