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
// #include "ops/ctc_loss_v2.h"
// #include "ir/dtype/type.h"
// #include "abstract/dshape.h"
// #include "utils/tensor_construct_utils.h"
// #include "ir/primitive.h"
// #include "abstract/abstract_value.h"
// #include "utils/ms_context.h"
// #include "ops/test_ops.h"
// #include "include/backend/optimizer/helper.h"

// namespace mindspore {
// namespace ops {
// struct CTCLossV2Params{
//     ShapeVector log_probs_shape;
//     TypePtr log_probs_type;
//     ShapeVector targets_shape;
//     TypePtr targets_type;
//     std::string input_lengths_type_name;
//     std::string target_lengths_type_name;


//     ValuePtr axis_value;
//     std::string axis_type_name;
//     ShapeVector out_shape;
//     TypePtr out_type;
// };

// class TestCTCLossV2 : public TestOps, public testing::WithParamInterface<CTCLossV2Params> {};

// TEST_P(TestCTCLossV2, ctc_loss_v2_dyn_shape) {
//     const auto &param = GetParam();
//     auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
//     auto axis_type = param.axis_type_name;
//     auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
//     ASSERT_NE(x, nullptr);
//     ASSERT_NE(expect, nullptr);
//     auto prim = std::make_shared<Primitive>(kNameCTCLossV2);
//     if (axis_type == "tensor") {
//         auto axis = std::make_shared<abstract::AbstractTensor>(param.axis_type, param.axis_shape);
//         axis->set_value(param.axis_value);
//         ASSERT_NE(axis, nullptr);
//         std::cout << "axis1: " << axis->ToString() << "\n";
//         auto out_abstract = opt::CppInferShapeAndType(prim, {x, axis});
//         ASSERT_NE(out_abstract, nullptr);
//         std::cout << "out_abstract1: " << out_abstract->ToString() << "\n";
//         std::cout << "expect1: " << expect->ToString() << "\n";
//         ASSERT_TRUE(*out_abstract == *expect);
//     } else if (axis_type == "scalar") {
//         auto axis = std::make_shared<abstract::AbstractScalar>(param.axis_value, param.axis_type);
//         ASSERT_NE(axis, nullptr);
//         std::cout << "axis1: " << axis->ToString() << "\n";
//         auto out_abstract = opt::CppInferShapeAndType(prim, {x, axis});
//         ASSERT_NE(out_abstract, nullptr);
//         std::cout << "out_abstract1: " << out_abstract->ToString() << "\n";
//         std::cout << "expect1: " << expect->ToString() << "\n";
//         ASSERT_TRUE(*out_abstract == *expect);
//     }
// }

// INSTANTIATE_TEST_CASE_P(TestCTCLossV2, TestCTCLossV2, testing::Values(
//     CTCLossV2Params{{2, 3, 4}, kInt32, {1}, kInt64, kValueAny, "tensor", {2, 3, 4}, kInt32},
//     CTCLossV2Params{{-1, 3, 4}, kInt32,  {1}, kInt64, kValueAny, "tensor", {-1, 3, 4}, kInt32},
//     CTCLossV2Params{{-2}, kInt32, {1}, kInt64, kValueAny, "tensor", {-2}, kInt32},
//     CTCLossV2Params{{2, 3, 4}, kInt32, {}, kInt64, kValueAny, "scalar", {2, 3, 4}, kInt32},
//     CTCLossV2Params{{-1, 3, 4}, kInt32,  {}, kInt64, kValueAny, "scalar", {-1, 3, 4}, kInt32},
//     CTCLossV2Params{{-2}, kInt32, {}, kInt64, kValueAny, "scalar", {-2}, kInt32}));

// }  // namespace ops
// }  // namespace mindspore