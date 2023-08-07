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
#include "ops/array_op_name.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "utils/ms_context.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore {
namespace ops {
struct TestSliceParams {
  ShapeVector input_shape;
  TypePtr input_type;
  ShapeVector begin;
  ShapeVector size;
  ShapeVector output_shape;
  TypePtr output_type;
  bool is_dyn_len;
};

const int32_t kUnknown = -1;
class TestSliceDyn : public TestOps, public testing::WithParamInterface<TestSliceParams> {};

TEST_P(TestSliceDyn, slice_dyn_shape) {
  const auto &param = GetParam();
  auto input = std::make_shared<abstract::AbstractTensor>(param.input_type, param.input_shape);

  AbstractBasePtrList begin_list;
  abstract::AbstractScalarPtr begin_elem = nullptr;
  for (auto elem : param.begin) {
    if (elem == kUnknown) {
      begin_elem = std::make_shared<abstract::AbstractScalar>();
      begin_elem->set_value(kValueAny);
    } else {
      begin_elem = std::make_shared<abstract::AbstractScalar>(elem);
    }
    begin_list.push_back(begin_elem);
  }
  auto begin = std::make_shared<abstract::AbstractTuple>(begin_list);
  if (param.is_dyn_len) {
    begin->CheckAndConvertToDynamicLenSequence();
  }

  AbstractBasePtrList size_list;
  abstract::AbstractScalarPtr s_elem = nullptr;
  for (auto elem : param.size) {
    if (elem == kUnknown) {
      s_elem = std::make_shared<abstract::AbstractScalar>();
      s_elem->set_value(kValueAny);
    } else {
      s_elem = std::make_shared<abstract::AbstractScalar>(elem);
    }
    size_list.push_back(s_elem);
  }
  auto size = std::make_shared<abstract::AbstractTuple>(size_list);
  if (param.is_dyn_len) {
    size->CheckAndConvertToDynamicLenSequence();
  }

  auto expect = std::make_shared<abstract::AbstractTensor>(param.output_type, param.output_shape);
  auto prim = std::make_shared<Primitive>(kSliceOpName);
  auto out_abstract = opt::CppInferShapeAndType(prim, {input, begin, size});
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestSliceDyn, TestSliceDyn,
                        testing::Values(TestSliceParams {{3, 2, 3}, kInt64, {1, 0, 0}, {1, 1, 3}, {1 ,1, 3}, kInt64,
                                                         false},
                                        TestSliceParams {{-1, -1, -1}, kInt64, {1, 0, 0}, {1, 1, 3}, {1 ,1, 3}, kInt64,
                                                         false},
                                        TestSliceParams {{-2}, kInt64, {1, 0, 0}, {1, 1, 3}, {1 ,1, 3}, kInt64, false},
                                        TestSliceParams {{3, 2, 3}, kInt64, {kUnknown, 0, 0},
                                                         {kUnknown, 1, kUnknown}, {-1 , 1, -1}, kInt64, false},
                                        TestSliceParams {{3, 2, 3}, kInt64, {1, 0, 0}, {1, 1, 3}, {-2}, kInt64, true}
                                        ));
}  // namespace ops
}  // namespace mindspore
