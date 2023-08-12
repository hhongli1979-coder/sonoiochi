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
#include "ops/grad/grid_sampler_3d_grad.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct GridSampler3DGradParams {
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

class TestGridSampler3DGrad : public TestOps, public testing::WithParamInterface<GridSampler3DGradParams> {};

TEST_P(TestGridSampler3DGrad, grid_sampler_3d_grad_dyn_shape) {
  const auto &param = GetParam();
  auto prim = std::make_shared<Primitive>(kNameGridSampler3DGrad);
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
  auto grid_sampler_3d_grad = std::make_shared<GridSampler3DGrad>();
  grid_sampler_3d_grad->Init();
  auto expect = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{dx, dgrid});
  auto out_abstract = GridSampler3DGradInfer(nullptr, prim, {grad, input_x, grid});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGridSampler3DGrad, TestGridSampler3DGrad,
                        testing::Values(
                          GridSampler3DGradParams{
                            {1, 2, 7, 8, 9},
                            kFloat16,
                            {1, 2, 3, 4, 5},
                            kFloat16,
                            {1, 7, 8, 9, 3},
                            kFloat16,
                            "nearest",
                            "relection",
                            true,
                            {1, 2, 3, 4, 5},
                            kFloat16,
                            {1, 7, 8, 9, 3},
                            kFloat16,
                          },
                          GridSampler3DGradParams{
                            {6, -1, 7, 8, 9},
                            kFloat32,
                            {6, -1, 3, 4, 5},
                            kFloat32,
                            {6, 7, 8, 9, 3},
                            kFloat32,
                            "nearest",
                            "zeros",
                            true,
                            {6, -1, 3, 4, 5},
                            kFloat32,
                            {6, 7, 8, 9, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {6, 2, -1, 8, 9},
                            kFloat64,
                            {6, 2, 3, 4, 5},
                            kFloat64,
                            {6, -1, 8, 9, 3},
                            kFloat64,
                            "nearest",
                            "relection",
                            true,
                            {6, 2, 3, 4, 5},
                            kFloat64,
                            {6, -1, 8, 9, 3},
                            kFloat64,
                          },
                          GridSampler3DGradParams{
                            {-1, 2, 7, -1, 9},
                            kFloat16,
                            {-1, 2, 3, -1, 5},
                            kFloat16,
                            {-1, 7, -1, 9, 3},
                            kFloat16,
                            "nearest",
                            "relection",
                            false,
                            {-1, 2, 3, -1, 5},
                            kFloat16,
                            {-1, 7, -1, 9, 3},
                            kFloat16,
                          },
                          GridSampler3DGradParams{
                            {-1, 2, -1, -1, -1},
                            kFloat32,
                            {-1, 2, 3, 4, 5},
                            kFloat32,
                            {-2},
                            kFloat32,
                            "nearest",
                            "zeros",
                            false,
                            {-1, 2, 3, 4, 5},
                            kFloat32,
                            {-1, -1, -1, -1, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {6, -1, 7, 8, 9},
                            kFloat64,
                            {-2},
                            kFloat64,
                            {6, 7, 8, 9, 3},
                            kFloat64,
                            "bilinear",
                            "relection",
                            false,
                            {6, -1, -1, -1, -1},
                            kFloat64,
                            {6, 7, 8, 9, 3},
                            kFloat64,
                          },
                          GridSampler3DGradParams{
                            {-1, -1, -1, -1, -1},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            "bilinear",
                            "relection",
                            false,
                            {-1, -1, -1, -1, -1},
                            kFloat32,
                            {-1, -1, -1, -1, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {6, -1, 7, 8, -1},
                            kFloat64,
                            {6, -1, 3, 4, 5},
                            kFloat64,
                            {6, 7, 8, -1, 3},
                            kFloat64,
                            "bilinear",
                            "relection",
                            false,
                            {6, -1, 3, 4, 5},
                            kFloat64,
                            {6, 7, 8, -1, 3},
                            kFloat64,
                          },
                          GridSampler3DGradParams{
                            {6, -1, 7, -1, -1},
                            kFloat32,
                            {6, -1, 3, 4, 5},
                            kFloat32,
                            {6, 7, -1, -1, 3},
                            kFloat32,
                            "bilinear",
                            "relection",
                            false,
                            {6, -1, 3, 4, 5},
                            kFloat32,
                            {6, 7, -1, -1, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {-1, -1, -1, -1, -1},
                            kFloat32,
                            {-1, -1, -1, 4, 5},
                            kFloat32,
                            {-1, -1, -1, -1, 3},
                            kFloat32,
                            "bilinear",
                            "relection",
                            false,
                            {-1, -1, -1, 4, 5},
                            kFloat32,
                            {-1, -1, -1, -1, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {1, 2, 7, 8, 9},
                            kFloat32,
                            {1, 2, 3, -1, 5},
                            kFloat32,
                            {1, 7, 8, 9, 3},
                            kFloat32,
                            "bilinear",
                            "relection",
                            false,
                            {1, 2, 3, -1, 5},
                            kFloat32,
                            {1, 7, 8, 9, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {-1, 2, 6, -1, 8},
                            kFloat32,
                            {-1, 2, -1, -1, -1},
                            kFloat32,
                            {-1, 6, -1, 8, 3},
                            kFloat32,
                            "bilinear",
                            "relection",
                            false,
                            {-1, 2, -1, -1, -1},
                            kFloat32,
                            {-1, 6, -1, 8, 3},
                            kFloat32,
                          },
                          GridSampler3DGradParams{
                            {1, 2, 6, 7, 8},
                            kFloat32,
                            {1, 2, -1, -1, -1},
                            kFloat32,
                            {1, 6, 7, 8, 3},
                            kFloat32,
                            "bilinear",
                            "relection",
                            false,
                            {1, 2, -1, -1, -1},
                            kFloat32,
                            {1, 6, 7, 8, 3},
                            kFloat32,
                          }));
}  // namespace ops
}  // namespace mindspore
