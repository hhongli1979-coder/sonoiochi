// /**
//  * Copyright 2023 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */
// #include <vector>
// #include <memory>
// #include "common/common_test.h"
// #include "ops/cummin.h"
// #include "ir/dtype/type.h"
// #include "abstract/dshape.h"
// #include "utils/tensor_construct_utils.h"
// #include "ir/primitive.h"
// #include "abstract/abstract_value.h"
// #include "ops/test_ops.h"
// #include "include/backend/optimizer/helper.h"

// namespace mindspore {
// namespace ops {
// struct CumminParams{
//     ShapeVector x_shape;
//     TypePtr x_type;
//     int64_t axis;
//     ShapeVector y_shape;
//     TypePtr y_type;
//     ShapeVector indices_shape;
//     TypePtr indices_type;
// };

// class TestCummin : public TestOps, public testing::WithParamInterface<CumminParams> {};

// TEST_P(TestCummin, cummin_dyn_shape) {
//     const auto &param = GetParam();
//     auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
//     auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
//     auto indices = std::make_shared<abstract::AbstractTensor>(param.indices_type, param.indices_shape);
//     ASSERT_NE(x, nullptr);
//     ASSERT_NE(y, nullptr);
//     ASSERT_NE(indices, nullptr);
//     auto expect = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{y, indices});
//     ASSERT_NE(expect, nullptr);
//     auto prim = std::make_shared<Primitive>(kNameCummin);
//     ASSERT_NE(prim, nullptr);
//     prim->set_attr("axis", MakeValue<int64_t>(param.axis));
//     auto out_abstract = opt::CppInferShapeAndType(prim, {x});
//     ASSERT_NE(out_abstract, nullptr);
//     std::cout << "out_abstract_cummin: " << out_abstract->ToString() << "\n";
//     std::cout << "expect_cummin: " << expect->ToString() << "\n";
//     ASSERT_TRUE(*out_abstract == *expect);
// }

// INSTANTIATE_TEST_CASE_P(TestCummin, TestCummin, testing::Values(
//     CumminParams{{2, 3, 4}, kFloat32, 0, {2, 3, 4}, kFloat32, {2, 3, 4}, kInt32},
//     CumminParams{{2, 3, -1}, kFloat32, 0, {2, 3, -1}, kFloat32, {2, 3, -1}, kInt32},
//     CumminParams{{-2}, kFloat32, 0, {-2}, kFloat32, {-2}, kInt32}));

// }  // namespace ops
// }  // namespace mindspore
