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
// #include "ops/cross.h"
// #include "ir/dtype/type.h"
// #include "abstract/dshape.h"
// #include "utils/tensor_construct_utils.h"
// #include "ir/primitive.h"
// #include "abstract/abstract_value.h"
// #include "ops/test_ops.h"
// #include "include/backend/optimizer/helper.h"

// namespace mindspore {
// namespace ops {
// struct CrossParams{
//     ShapeVector x_shape;
//     TypePtr x_type;
//     ShapeVector y_shape;
//     TypePtr y_type;
//     int64_t axis;
//     ShapeVector out_shape;
//     TypePtr out_type;
// };

// class TestCross : public TestOps, public testing::WithParamInterface<CrossParams> {};

// TEST_P(TestCross, cross_dyn_shape) {
//     const auto &param = GetParam();
//     auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
//     auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
//     auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
//     ASSERT_NE(x, nullptr);
//     ASSERT_NE(y, nullptr);
//     ASSERT_NE(expect, nullptr);
//     auto cross_op = std::make_shared<Cross>();
//     cross_op->Init();
//     auto prim = std::make_shared<Primitive>(kNameCross);
//     prim->set_attr("axis", MakeValue<int64_t>(param.axis));
//     auto out_abstract = opt::CppInferShapeAndType(prim, {x, y});
//     ASSERT_NE(out_abstract, nullptr);
//     std::cout << "out_abstract1: " << out_abstract->ToString() << "\n";
//     std::cout << "expect1: " << expect->ToString() << "\n";
//     ASSERT_TRUE(*out_abstract == *expect);
// }

// INSTANTIATE_TEST_CASE_P(TestCross, TestCross, testing::Values(
//     CrossParams{{2, 3}, kInt32, {2, 3}, kInt32, 1, {2, 3}, kInt32},
//     CrossParams{{2, 3}, kInt32, {-1, 3}, kInt32, 1, {2, 3}, kInt32},
//     CrossParams{{2, 3}, kInt32, {-2}, kInt32, 1, {2, 3}, kInt32},
//     CrossParams{{-1, 3}, kInt32, {-1, 3}, kInt32, 1, {-1, 3}, kInt32},
//     CrossParams{{-1, 3}, kInt32, {-2}, kInt32, 1, {-1, 3}, kInt32},
//     CrossParams{{-2}, kInt32, {-2}, kInt32, 1, {-2}, kInt32},
//     CrossParams{{-1, 1, 4}, kInt32, {1, -1, 4}, kInt32, {-1, -1, 4}, kInt32},
//     CrossParams{{2, 1, 1, -1}, kInt32, {-1, -1, 1}, kInt32, {2, -1, -1, -1}, kInt32},
//     CrossParams{{5, 3, -1}, kInt32, {-1, -1, 2}, kInt32, {5, 3, 2}, kInt32},
//     CrossParams{{5, 3, -1}, kInt32, {3, -1, -1, 2}, kInt32, {3, 5, 3, 2}, kInt32}));

// }  // namespace ops
// }  // namespace mindspore