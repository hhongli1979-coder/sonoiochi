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
#include "ops/dropout.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "include/backend/optimizer/helper.h"
// #include "mindspore/ccsrc/backend/operator/ops_backend_infer_function.h"

namespace mindspore {
namespace ops {
struct DropoutParams{
    ShapeVector x_shape;
    TypePtr x_type;
    ShapeVector output_shape;
    TypePtr output_type;
    ShapeVector mask_shape;
    TypePtr mask_type;
};

class TestDropout : public TestOps, public testing::WithParamInterface<DropoutParams> {};

TEST_P(TestDropout, dropout_dyn_shape) {
    const auto &param = GetParam();
    auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
    auto output = std::make_shared<abstract::AbstractTensor>(param.output_type, param.output_shape);
    auto mask = std::make_shared<abstract::AbstractTensor>(param.mask_type, param.mask_shape);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(mask, nullptr);
    auto expect = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{output, mask});
    ASSERT_NE(expect, nullptr);
    auto prim = std::make_shared<Primitive>(kNameDropout);
    ASSERT_NE(prim, nullptr);
    auto out_abstract = opt::CppInferShapeAndType(prim, {x});
    ASSERT_NE(out_abstract, nullptr);
    ASSERT_TRUE(*out_abstract == *expect);


    // ///zh method
    // const auto &param = GetParam();
    // auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
    // ASSERT_NE(x, nullptr);
    // auto dropout = std::make_shared<Dropout>();
    // dropout->Init();
    // auto prim = std::make_shared<Primitive>(kNameDropout);
    // auto found = abstract::GetBackendPrimitiveInferImpl(prim);
    // auto infer = found.value();
    // auto out_abstract = infer.InferShape(prim, {x});
    // ASSERT_NE(out_abstract, nullptr);
    // EXPECT_EQ(out_abstract->isa<abstract::AbstractTuple>(), true);
    // auto shape_ptr = out_abstract->BuildShape();
    // ASSERT_NE(shape_ptr, nullptr);
    // EXPECT_EQ(shape_ptr->isa<abstract::TupleShape>(), true);
    // auto shape = shape_ptr->cast<>(abstract::TupleShapePtr);
    // ASSERT_NE(shape, nullptr);
    // auto shape_vec = shape->shape();
    // EXPECT_EQ(shape_vec.size(), 2);
    // std::vector<ShapeVector> expect_shape = {
    //     param.output_shape, param.mask_shape
    // };
    // for (size_t i = 0; i < shape_vec.size(); ++i) {
    //     auto shape = shape_vec[i]->cast<abstract::ShapePtr>()->shape();
    //     ASSERT_TRUE(shape == expect_shape[i]);
    // }

}

INSTANTIATE_TEST_CASE_P(TestDropout, TestDropout, testing::Values(
    DropoutParams{{2, 3}, kFloat32, {2, 3}, kFloat32, {2, 3}, kFloat32},
    DropoutParams{{2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32},
    DropoutParams{{-1, 3}, kFloat32, {-1, 3}, kFloat32, {-1, 3}, kFloat32},
    DropoutParams{{-1, 3, 4}, kFloat32, {-1, 3, 4}, kFloat32, {-1, 3, 4}, kFloat32},
    DropoutParams{{-2}, kFloat32, {-2}, kFloat32, {-2}, kFloat32}));

}  // namespace ops
}  // namespace mindspore
