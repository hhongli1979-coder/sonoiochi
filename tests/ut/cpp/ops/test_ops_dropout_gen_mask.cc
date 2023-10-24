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
#include "ops/dropout_gen_mask.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DropoutGenMaskParams{
    ValuePtr shape;
    ShapeVector keep_prob_shape;
    TypePtr keep_prob_type;
    ValuePtr keep_prob_value;
    ShapeVector output_shape;
    TypePtr output_type;
};

class TestDropoutGenMask : public TestOps, public testing::WithParamInterface<DropoutGenMaskParams> {};

TEST_P(TestDropoutGenMask, dropout_gen_mask_dyn_shape) {
    const auto &param = GetParam();
    auto shape = param.shape->ToAbstract();
    auto keep_prob = std::make_shared<abstract::AbstractTensor>(param.keep_prob_type, param.keep_prob_shape);
    keep_prob->set_value(param.keep_prob_value);
    auto expect = std::make_shared<abstract::AbstractTensor>(param.output_type, param.output_shape);
    ASSERT_NE(shape, nullptr);
    ASSERT_NE(keep_prob, nullptr);
    ASSERT_NE(expect, nullptr);
    auto prim = std::make_shared<Primitive>(kNameDropoutGenMask);
    ASSERT_NE(prim, nullptr);
    auto out_abstract = opt::CppInferShapeAndType(prim, {shape, keep_prob});
    ASSERT_NE(out_abstract, nullptr);
    std::cout << "out_abstract1: " << out_abstract->ToString() << "\n";
    std::cout << "expect1: " << expect->ToString() << "\n";
    ASSERT_TRUE(*out_abstract == *expect);

}

INSTANTIATE_TEST_CASE_P(TestDropoutGenMask, TestDropoutGenMask, testing::Values(
    DropoutGenMaskParams{CreateTuple({10, 3, 4}), {}, kFloat32, CreateScalar(0.5), {-1}, kUInt8},
    DropoutGenMaskParams{CreateTuple({2, kValueAny, 4}), {}, kFloat32, CreateScalar(0.5), {-1}, kUInt8},
    DropoutGenMaskParams{CreateTuple({kValueAny}), {}, kFloat32, CreateScalar(0.5), {-1}, kUInt8}));

}  // namespace ops
}  // namespace mindspore

