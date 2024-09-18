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
#include <memory>
#include "common/common_test.h"
#include "infer/ops_func_impl/t_ext.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"

namespace mindspore {
namespace ops {
OP_FUNC_IMPL_TEST_DECLARE(TExt, EltwiseOpParams);

OP_FUNC_IMPL_TEST_CASES(TExt, testing::Values(EltwiseOpParams{{2, 3}, kBool, {3, 2}, kBool},
                                             EltwiseOpParams{{2, 3}, kUInt8, {3, 2}, kUInt8},
                                             EltwiseOpParams{{2, 3}, kInt8, {3, 2}, kInt8},
                                             EltwiseOpParams{{2, 3}, kInt16, {3, 2}, kInt16},
                                             EltwiseOpParams{{2, 3}, kInt32, {3, 2}, kInt32},
                                             EltwiseOpParams{{2, 3}, kInt64, {3, 2}, kInt64},
                                             EltwiseOpParams{{2, 3}, kFloat16, {3, 2}, kFloat16},
                                             EltwiseOpParams{{4, 5}, kFloat32, {5, 4}, kFloat32},
                                             EltwiseOpParams{{3}, kFloat32, {3}, kFloat32},
                                             EltwiseOpParams{{0}, kFloat32, {0}, kFloat32}));
}  // namespace ops
}  // namespace mindspore
