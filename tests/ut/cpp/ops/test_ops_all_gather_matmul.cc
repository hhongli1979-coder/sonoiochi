/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "infer/ops_func_impl/all_gather_matmul.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "ops/test_ops_cmp_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"

namespace mindspore {
namespace ops {
namespace {
struct Shapes {
  ShapeVector x1_shape;
  ShapeVector x2_shape;
  bool trans_x1;
  bool trans_x2;
  int64_t rank_size;
  bool is_success;
  ShapeVector output_shape;
  ShapeVector gather_out_shape;
};

struct Types {
  TypePtr x1_type;
  TypePtr x2_type;
  bool is_success;
  TypePtr output_type;
  TypePtr gather_out_type;
};
}  // namespace

class TestAllGatherMatmul : public TestOps, public testing::WithParamInterface<std::tuple<Shapes, Types>> {};

TEST_P(TestAllGatherMatmul, all_gather_matmul) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &type_param = std::get<1>(GetParam());
  auto prim = std::make_shared<Primitive>(kNameAllGatherMatmul);

  auto x1 = std::make_shared<abstract::AbstractTensor>(type_param.x1_type, shape_param.x1_shape);
  auto x2 = std::make_shared<abstract::AbstractTensor>(type_param.x2_type, shape_param.x2_shape);
  auto bias = std::make_shared<abstract::AbstractNone>();
  auto trans_x1 = CreateScalar(shape_param.trans_x1)->ToAbstract();
  auto trans_x2 = CreateScalar(shape_param.trans_x2)->ToAbstract();
  auto group = CreateScalar("group")->ToAbstract();
  auto rank_size = CreatePyInt(shape_param.rank_size)->ToAbstract();
  auto gather_index = CreatePyInt(0)->ToAbstract(); // the default value of gather_index is 0
  auto comm_turn = CreatePyInt(0)->ToAbstract(); // the default value of comm_turn is 0
  auto stream_mode = CreatePyInt(1)->ToAbstract(); // the default value of stream_mode is 1
  prim->AddAttr(kAttrRankSize, MakeValue(shape_param.rank_size)); // todo 删掉试试

  OpFuncImplPtr func_impl = std::make_shared<AllGatherMatmulFuncImpl>();
  if (shape_param.is_success && type_param.is_success) {
    auto [expect_output_shape, expect_output_type] = MakeOutputTupleShapeAndType(
      std::vector<ShapeVector>{shape_param.output_shape, shape_param.gather_out_shape},
      std::vector<TypePtr>{type_param.output_type, type_param.gather_out_type}
    );
    auto inferred_shape = func_impl->InferShape(prim, {x1, x2, bias, trans_x1, trans_x2, group, rank_size, gather_index, comm_turn, stream_mode});
    auto inferred_type = func_impl->InferType(prim, {x1, x2, bias, trans_x1, trans_x2, group, rank_size, gather_index, comm_turn, stream_mode});
    ShapeCompare(inferred_shape, expect_output_shape);
    TypeCompare(inferred_type, expect_output_type);
  } else if (!shape_param.is_success) {
    ASSERT_ANY_THROW(func_impl->InferShape(prim, {x1, x2, bias, trans_x1, trans_x2, group, rank_size, gather_index, comm_turn, stream_mode}));
  } else if (!type_param.is_success) {
    ASSERT_ANY_THROW(func_impl->InferType(prim, {x1, x2, bias, trans_x1, trans_x2, group, rank_size, gather_index, comm_turn, stream_mode}));
  }
}

INSTANTIATE_TEST_CASE_P(
  TestAllGatherMatmulInstantiation, TestAllGatherMatmul,
  testing::Combine(
    testing::ValuesIn({
      Shapes{{2, 3}, {3, 5}, false, false, 7, true, {14, 5}, {14, 3}},
      Shapes{{3, 2}, {3, 5}, true, false, 7, true, {14, 5}, {14, 3}},
      Shapes{{2, 3}, {5, 3}, false, true, 7, true, {14, 5}, {14, 3}},
      Shapes{{3, 2}, {5, 3}, true, true, 7, true, {14, 5}, {14, 3}},
      Shapes{{2, 3, 5}, {5, 7}, false, false, 11, false}, // the rank of x1 must be 2
      Shapes{{2, 3}, {5, 3, 7}, false, false, 11, false}, // the rank of x2 must be 2
      Shapes{{2, 3}, {5, 7}, false, false, 11, false}, // the column of x1 must be equal to the row of x2
      Shapes{{2, 3}, {3, 5}, false, false, 0, false}, // the rank_size must be a positive integer
    }),
    testing::ValuesIn({
      Types{kFloat16, kFloat16, true, kFloat16, kFloat16},
      Types{kBFloat16, kBFloat16, true, kBFloat16, kBFloat16},
      Types{kFloat32, kFloat32, false}, // unsupported type
      Types{kFloat16, kBFloat16, false}, // inconsistent type
    })
  )
);
}  // namespace ops
}  // namespace mindspore
