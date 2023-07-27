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
#include "ops/sequence_op_name.h"
#include "ops/sequence_add.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "utils/ms_context.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct TestSequenceAddParams {
  std::vector<int> x1;
  std::vector<int> x2;
  std::vector<int> out;
};

class TestSequenceAddDyn : public TestOps, public testing::WithParamInterface<TestSequenceAddParams> {};

TEST_P(TestSequenceAddDyn, sequence_add_dyn_shape) {
  const auto &param = GetParam();
  AbstractBasePtrList list1;
  for (auto elem : param.x1) {
    auto s_elem = std::make_shared<abstract::AbstractScalar>(elem);
    list1.push_back(s_elem);
  }

  AbstractBasePtrList list2;
  for (auto elem : param.x2) {
    auto s_elem = std::make_shared<abstract::AbstractScalar>(elem);
    list2.push_back(s_elem);
  }

  auto x1 = std::make_shared<abstract::AbstractTuple>(list1);
  x1->CheckAndConvertToDynamicLenSequence();
  auto x2 = std::make_shared<abstract::AbstractTuple>(list2);
  x2->CheckAndConvertToDynamicLenSequence();
  auto prim = std::make_shared<Primitive>(kSequenceAddOpName);
  auto out_abstract = SequenceAddInferInner(prim, {x1, x2});

  AbstractBasePtrList out_list;
  for (auto elem : param.out) {
    auto s_elem = std::make_shared<abstract::AbstractScalar>(elem);
    out_list.push_back(s_elem);
  }
  auto expect = std::make_shared<abstract::AbstractTuple>(out_list);
  expect->CheckAndConvertToDynamicLenSequence();
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestSequenceAddDyn, TestSequenceAddDyn,
                        testing::Values(TestSequenceAddParams {std::vector<int> {1, 2, 3},
                                                               std::vector<int> {4, 5, 6},
                                                               std::vector<int> {1, 2, 3, 4, 5, 6}}));
}  // namespace ops
}  // namespace mindspore
