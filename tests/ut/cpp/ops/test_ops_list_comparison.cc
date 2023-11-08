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
#include "ops/ops_func_impl/list_equal.h"
#include "ops/ops_func_impl/list_greater_equal.h"
#include "ops/ops_func_impl/list_greater_than.h"
#include "ops/ops_func_impl/list_less_equal.h"
#include "ops/ops_func_impl/list_less_than.h"
#include "ops/test_ops.h"
#include "test_ops_cmp_utils.h"
namespace mindspore {
namespace ops {
auto ListComparsionOpCases =
  testing::Values(SeqComparsionOpParams{true, true, true, std::vector<ShapeVector>{{2, 3}, {2, 3}}, kInt32,
                                        std::vector<ShapeVector>{{2, 3}, {2, 3}}, kInt32},

                  SeqComparsionOpParams{true, false, true, std::vector<ShapeVector>{{2, 3}, {2, 3}}, kInt32,
                                        std::vector<ShapeVector>{{2, 3}, {2, 3}}, kInt32},

                  SeqComparsionOpParams{true, true, false, std::vector<ShapeVector>{{1, 2, 3}}, kInt32,
                                        std::vector<ShapeVector>{{4, 5, 6}}, kInt32},

                  SeqComparsionOpParams{true, false, false, std::vector<ShapeVector>{{1, 2, 3}}, kInt32,
                                        std::vector<ShapeVector>{{4, 5, 6}}, kInt32});

OP_FUNC_IMPL_TEST_DECLARE(ListEqual, SeqComparsionOpParams);
OP_FUNC_IMPL_TEST_DECLARE(ListGreaterEqual, SeqComparsionOpParams);
OP_FUNC_IMPL_TEST_DECLARE(ListGreaterThan, SeqComparsionOpParams);
OP_FUNC_IMPL_TEST_DECLARE(ListLessEqual, SeqComparsionOpParams);
OP_FUNC_IMPL_TEST_DECLARE(ListLessThan, SeqComparsionOpParams);

OP_FUNC_IMPL_TEST_CASES(ListEqual, ListComparsionOpCases);
OP_FUNC_IMPL_TEST_CASES(ListGreaterEqual, ListComparsionOpCases);
OP_FUNC_IMPL_TEST_CASES(ListGreaterThan, ListComparsionOpCases);
OP_FUNC_IMPL_TEST_CASES(ListLessEqual, ListComparsionOpCases);
OP_FUNC_IMPL_TEST_CASES(ListLessThan, ListComparsionOpCases);

}  // namespace ops
}  // namespace mindspore
