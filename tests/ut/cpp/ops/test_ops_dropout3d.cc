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
// #include "ops/dropout_nd.h"
// #include "ir/dtype/type.h"
// #include "abstract/dshape.h"
// #include "utils/tensor_construct_utils.h"
// #include "ir/primitive.h"
// #include "abstract/abstract_value.h"
// #include "ops/test_ops.h"
// #include "include/backend/optimizer/helper.h"
// // #include "mindspore/ccsrc/backend/operator/ops_backend_infer_function.h"

// namespace mindspore {
// namespace ops {
// struct Dropout3DParams{
//     ShapeVector x_shape;
//     TypePtr x_type;
//     ShapeVector output_shape;
//     TypePtr output_type;
//     ShapeVector mask_shape;
//     TypePtr mask_type;
// };

// class TestDropout3D : public TestOps, public testing::WithParamInterface<Dropout3DParams> {};

// TEST_P(TestDropout3D, dropout3d_dyn_shape) {
//     const auto &param = GetParam();
//     auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
//     auto output = std::make_shared<abstract::AbstractTensor>(param.output_type, param.output_shape);
//     auto mask = std::make_shared<abstract::AbstractTensor>(param.mask_type, param.mask_shape);
//     ASSERT_NE(x, nullptr);
//     ASSERT_NE(output, nullptr);
//     ASSERT_NE(mask, nullptr);
//     auto expect = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{output, mask});
//     ASSERT_NE(expect, nullptr);
//     auto prim = std::make_shared<Primitive>(kDropout3DOpName);
//     ASSERT_NE(prim, nullptr);
//     auto out_abstract = opt::CppInferShapeAndType(prim, {x});
//     ASSERT_NE(out_abstract, nullptr);
//     ASSERT_TRUE(*out_abstract == *expect);
// }

// INSTANTIATE_TEST_CASE_P(TestDropout3D, TestDropout3D, testing::Values(
//     Dropout3DParams{{2, 3, 4, 5, 6}, kFloat32, {2, 3, 4, 5, 6}, kFloat32, {2, 3, 4, 5, 6}, kBool},
//     Dropout3DParams{{2, 3, 4, 5, -1}, kFloat32, {2, 3, 4, 5, -1}, kFloat32, {2, 3, 4, 5, -1}, kBool},
//     Dropout3DParams{{-2}, kFloat32, {-2}, kFloat32, {-1, -1, -1, -1, -1}, kBool}));

// }  // namespace ops
// }  // namespace mindspore
