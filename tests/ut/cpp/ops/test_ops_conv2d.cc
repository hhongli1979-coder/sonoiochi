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
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/conv_2d.h"
#include "ops/test_value_utils.h"
#include "mindapi/base/format.h"

namespace mindspore {
namespace ops {

struct Conv2DShape {
  std::vector<int64_t> x_shape;
  std::vector<int64_t> w_shape;
  std::vector<int64_t> bias_shape;
  ValuePtr out_channel;
  ValuePtr kernel_size;
  ValuePtr mode;
  ValuePtr pad_mode;
  ValuePtr pad;
  ValuePtr stride;
  ValuePtr dilation;
  ValuePtr group;
  ValuePtr data_format;
  std::vector<int64_t> out_shape;
};

struct Conv2DType {
  TypePtr x_type;
  TypePtr w_type;
  TypePtr bias_type;
  TypePtr out_type;
};

class TestConv2D : public TestOps, public testing::WithParamInterface<std::tuple<Conv2DShape, Conv2DType>> {};

TEST_P(TestConv2D, Conv2D_dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());

  Conv2DFuncImpl conv2d_func_impl;
  auto prim = std::make_shared<Primitive>("Conv2D");
  auto x = std::make_shared<abstract::AbstractTensor>(dtype_param.x_type, shape_param.x_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(dtype_param.w_type, shape_param.w_shape);
  auto bias = std::make_shared<abstract::AbstractTensor>(dtype_param.bias_type, shape_param.bias_shape);

  auto expect_shape = std::make_shared<abstract::TensorShape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_type);

  auto out_shape = conv2d_func_impl.InferShape(
    prim, {x, y, bias, shape_param.out_channel->ToAbstract(), shape_param.kernel_size->ToAbstract(),
           shape_param.mode->ToAbstract(), shape_param.pad_mode->ToAbstract(), shape_param.pad->ToAbstract(),
           shape_param.stride->ToAbstract(), shape_param.dilation->ToAbstract(), shape_param.group->ToAbstract(),
           shape_param.data_format->ToAbstract()});
  ASSERT_TRUE(*out_shape == *expect_shape);
  auto out_dtype = conv2d_func_impl.InferType(
    prim, {x, y, bias, shape_param.out_channel->ToAbstract(), shape_param.kernel_size->ToAbstract(),
           shape_param.mode->ToAbstract(), shape_param.pad_mode->ToAbstract(), shape_param.pad->ToAbstract(),
           shape_param.stride->ToAbstract(), shape_param.dilation->ToAbstract(), shape_param.group->ToAbstract(),
           shape_param.data_format->ToAbstract()});
  ASSERT_TRUE(*out_dtype == *expect_dtype);
}

auto Conv2DOpShapeTestCases = testing::ValuesIn(
  {Conv2DShape{{10, 32, 32, 32},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 32, 32}},
   Conv2DShape{{10, 32, 32, 32},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::PAD),
               CreatePyIntList({4, 10, 4, 10}),
               CreatePyIntList({1, 1}),
               CreatePyIntList({1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 44, 44}},
   Conv2DShape{{10, 32, 32, 32},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::VALID),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1}),
               CreatePyIntList({1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 30, 30}},
   Conv2DShape{{10, 32, 32, 32},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::VALID),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({2, 2}),
               CreatePyIntList({1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 15, 15}},
   Conv2DShape{{10, 8, 8, 32},
               {32, 3, 3, 32},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NHWC),
               {10, 8, 8, 32}},
   Conv2DShape{{-1, 32, 32, 32},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {-1, 32, 32, 32}},
   Conv2DShape{{-1, 32, -1, 32},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {-1, 32, -1, 32}},
   Conv2DShape{{10, 32, 32, 32},
               {-1, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 32, 32}},
   Conv2DShape{{-1, 32, 32, 32},
               {-1, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {-1, 32, 32, 32}},
   Conv2DShape{{-1, 32, -1, -1},
               {-1, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {-1, 32, -1, -1}},
   Conv2DShape{{-2},
               {32, 32, 3, 3},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {-2}},
   Conv2DShape{{10, 32, 32, 32},
               {-2},
               {32},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {-2}},
   Conv2DShape{{10, 32, 32, 32},
               {32, 32, 3, 3},
               {-1},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 32, 32}},
   Conv2DShape{{10, 32, 32, 32},
               {32, 32, 3, 3},
               {-2},
               CreatePyInt(32),
               CreatePyIntList({3, 3}),
               CreatePyInt(1),
               CreatePyInt(PadMode::SAME),
               CreatePyIntList({0, 0, 0, 0}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyIntList({1, 1, 1, 1}),
               CreatePyInt(1),
               CreatePyInt(Format::NCHW),
               {10, 32, 32, 32}}});

auto Conv2DOpTypeTestCases = testing::ValuesIn({
  Conv2DType{kFloat16, kFloat16, kFloat16, kFloat16},
  Conv2DType{kFloat32, kFloat32, kFloat32, kFloat32},
});

INSTANTIATE_TEST_CASE_P(TestConv2D, TestConv2D, testing::Combine(Conv2DOpShapeTestCases, Conv2DOpTypeTestCases));
}  // namespace ops
}  // namespace mindspore
