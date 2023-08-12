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
#include "ops/grad/grid_sampler_2d_grad.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct GridSampler2DGradParams {
  ShapeVector grad_shape;
  TypePtr grad_type;
  ShapeVector input_x_shape;
  TypePtr input_x_type;
  ShapeVector grid_shape;
  TypePtr grid_type;
  string interpolation_mode = "bilinear";
  string padding_mode = "zeros";
  bool align_corners = false;
  ShapeVector dx_shape;
  TypePtr dx_type;
  ShapeVector dgrid_shape;
  TypePtr dgrid_type;
};

class TestGridSampler2DGrad : public TestOps, public testing::WithParamInterface<GridSampler2DGradParams> {};

TEST_P(TestGridSampler2DGrad, grid_sampler_2d_grad_dyn_shape) {
  const auto &param = GetParam();
  auto prim = std::make_shared<Primitive>(kNameGridSampler2DGrad);
  ASSERT_NE(prim, nullptr);
  prim->set_attr("interpolation_mode", MakeValue<std::string>(param.interpolation_mode));
  prim->set_attr("padding_mode", MakeValue<std::string>(param.padding_mode));
  prim->set_attr("align_corners", MakeValue<bool>(param.align_corners));
  auto grad = std::make_shared<abstract::AbstractTensor>(param.grad_type, param.grad_shape);
  auto input_x = std::make_shared<abstract::AbstractTensor>(param.input_x_type, param.input_x_shape);
  auto grid = std::make_shared<abstract::AbstractTensor>(param.grid_type, param.grid_shape);
  auto dx = std::make_shared<abstract::AbstractTensor>(param.dx_type, param.dx_shape);
  auto dgrid = std::make_shared<abstract::AbstractTensor>(param.dgrid_type, param.dgrid_shape);
  ASSERT_NE(grad, nullptr);
  ASSERT_NE(input_x, nullptr);
  ASSERT_NE(grid, nullptr);
  auto grid_sampler_2d_grad = std::make_shared<GridSampler2DGrad>();
  grid_sampler_2d_grad->Init();
  auto expect = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{dx, dgrid});

  auto out_abstract = GridSampler2DGradInfer(nullptr, prim, {grad, input_x, grid});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGridSampler2DGrad, TestGridSampler2DGrad,
                        testing::Values(
                          GridSampler2DGradParams{
                            {1, 2, 6, 7},
                            kFloat16,
                            {1, 2, 3, 4},
                            kFloat16,
                            {1, 6, 7, 2},
                            kFloat16,
                            "nearest",
                            "relection",
                            true,
                            {1, 2, 3, 4},
                            kFloat16,
                            {1, 6, 7, 2},
                            kFloat16,
                          },
                          GridSampler2DGradParams{
                            {-1, 2, 6, 7},
                            kFloat32,
                            {-1, 2, 3, 4},
                            kFloat32,
                            {-1, 6, 7, 2},
                            kFloat32,
                            "nearest",
                            "zeros",
                            true,
                            {-1, 2, 3, 4},
                            kFloat32,
                            {-1, 6, 7, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {1, 2, -1, 7},
                            kFloat64,
                            {1, 2, 3, 4},
                            kFloat64,
                            {1, -1, 7, 2},
                            kFloat64,
                            "nearest",
                            "relection",
                            true,
                            {1, 2, 3, 4},
                            kFloat64,
                            {1, -1, 7, 2},
                            kFloat64,
                          },
                          GridSampler2DGradParams{
                            {-1, 2, -1, 7},
                            kFloat16,
                            {-1, 2, 3, 4},
                            kFloat16,
                            {-1, -1, 7, 2},
                            kFloat16,
                            "nearest",
                            "relection",
                            false,
                            {-1, 2, 3, 4},
                            kFloat16,
                            {-1, -1, 7, 2},
                            kFloat16,
                          },
                          GridSampler2DGradParams{
                            {-1, 3, -1, -1},
                            kFloat32,
                            {-1, 3, 4, 5},
                            kFloat32,
                            {-2},
                            kFloat32,
                            "nearest",
                            "zeros",
                            false,
                            {-1, 3, 4, 5},
                            kFloat32,
                            {-1, -1, -1, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {5, -1, -1, 7},
                            kFloat64,
                            {-2},
                            kFloat64,
                            {5, -1, 7, 2},
                            kFloat64,
                            "bilinear",
                            "relection",
                            false,
                            {5, -1, -1, -1},
                            kFloat64,
                            {5, -1, 7, 2},
                            kFloat64,
                          },
                          GridSampler2DGradParams{
                            {-1, -1, -1, -1},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            "bilinear",
                            "zeros",
                            false,
                            {-1, -1, -1, -1},
                            kFloat32,
                            {-1, -1, -1, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {5, -1, 6, -1},
                            kFloat64,
                            {5, -1, 3, 4},
                            kFloat64,
                            {5, 6, -1, 2},
                            kFloat64,
                            "bilinear",
                            "zeros",
                            false,
                            {5, -1, 3, 4},
                            kFloat64,
                            {5, 6, -1, 2},
                            kFloat64,
                          },
                          GridSampler2DGradParams{
                            {-1, -1, 6, -1},
                            kFloat32,
                            {-1, -1, 3, 4},
                            kFloat32,
                            {-1, 6, -1, 2},
                            kFloat32,
                            "bilinear",
                            "zeros",
                            false,
                            {-1, -1, 3, 4},
                            kFloat32,
                            {-1, 6, -1, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {-1, -1, -1, -1},
                            kFloat32,
                            {-1, -1, -1, 4},
                            kFloat32,
                            {-1, -1, -1, 2},
                            kFloat32,
                            "bilinear",
                            "zeros",
                            false,
                            {-1, -1, -1, 4},
                            kFloat32,
                            {-1, -1, -1, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {1, 2, 6, 7},
                            kFloat32,
                            {1, 2, -1, 4},
                            kFloat32,
                            {1, 6, 7, 2},
                            kFloat32,
                            "bilinear",
                            "zeros",
                            false,
                            {1, 2, -1, 4},
                            kFloat32,
                            {1, 6, 7, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {1, -1, 6, -1},
                            kFloat32,
                            {1, -1, -1, -1},
                            kFloat32,
                            {1, 6, -1, 2},
                            kFloat32,
                            "bilinear",
                            "zeros",
                            false,
                            {1, -1, -1, -1},
                            kFloat32,
                            {1, 6, -1, 2},
                            kFloat32,
                          },
                          GridSampler2DGradParams{
                            {5, -1, -1, 1},
                            kFloat32,
                            {5, -1, -1, -1},
                            kFloat32,
                            {5, -1, 1, 2},
                            kFloat32,
                            "bilinear",
                            "zeros",
                            false,
                            {5, -1, -1, -1},
                            kFloat32,
                            {5, -1, 1, 2},
                            kFloat32,
                          }));
}  // namespace ops
}  // namespace mindspore
