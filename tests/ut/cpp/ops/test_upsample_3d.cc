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

// testcase for ResizeBicubic, ResizeBilinearV2, ResizeNearestNeighborV2

#include <vector>
#include <memory>
#include "common/common_test.h"
#include "ops/ops_func_impl/upsample_nearest3d.h"
#include "ops/ops_func_impl/upsample_trilinear3d.h"
#include "ops/ops_func_impl/resize_nearest_neighbor_v2.h"
#include "ops/auto_generate/gen_ops_name.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "ops/test_ops_cmp_utils.h"

namespace mindspore {
namespace ops {
struct Upsample3DParams {
  ShapeVector image_shape;
  TypePtr image_type;
  ValuePtr size;    // tuple[int*3]
  ValuePtr scales;  // tuple[float*3]
  ShapeVector out_shape;
  TypePtr out_type;
};

static std::map<std::string, OpFuncImplPtr> upsample_3d_func_impl = {
  {kNameUpsampleNearest3D, std::make_shared<UpsampleNearest3DFuncImpl>()},
  {kNameUpsampleTrilinear3D, std::make_shared<UpsampleTrilinear3DFuncImpl>()},
};

class TestUpsample3D : public TestOps,
                       public testing::WithParamInterface<std::tuple<const char *, Upsample3DParams>> {};

TEST_P(TestUpsample3D, dyn_shape) {
  const auto &upsample_mode = std::get<0>(GetParam());
  const auto &param = std::get<1>(GetParam());
  auto image = std::make_shared<abstract::AbstractTensor>(param.image_type, param.image_shape);
  ASSERT_NE(image, nullptr);
  auto size = param.size->ToAbstract();
  ASSERT_NE(size, nullptr);
  auto scales = param.scales->ToAbstract();
  ASSERT_NE(scales, nullptr);

  auto op_itr = upsample_3d_func_impl.find(upsample_mode);
  ASSERT_TRUE(op_itr != upsample_3d_func_impl.end());
  auto op_impl = op_itr->second;
  ASSERT_NE(op_impl, nullptr);

  auto prim = std::make_shared<Primitive>(upsample_mode);
  auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  auto inferred_shape = op_impl->InferShape(prim, {image, size, scales});
  auto inferred_type = op_impl->InferType(prim, {image, size, scales});
  ShapeCompare(inferred_shape, expect_shape);
  TypeCompare(inferred_type, expect_type);
}

namespace {
float scale = 0.5;
auto UpsampleDynTestCase = testing::ValuesIn(
  {Upsample3DParams{{1, 3, 8, 8, 8}, kFloat32, CreatePyIntTuple({4, 4, 4}), kNone, {1, 3, 4, 4, 4}, kFloat32},
   Upsample3DParams{{1, 3, 8, 8, 8}, kFloat32, kNone, CreateTuple({scale, scale, scale}), {1, 3, 4, 4, 4}, kFloat32},
   Upsample3DParams{
     {1, 3, 8, 8, 8}, kFloat32, CreatePyIntTuple({4, kValueAny, kValueAny}), kNone, {1, 3, 4, -1, -1}, kFloat32},
   Upsample3DParams{
     {1, 3, 8, 8, 8}, kFloat32, kNone, CreateTuple({scale, kValueAny, kValueAny}), {1, 3, 4, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, 8, 8},
                    kFloat32,
                    CreatePyIntTuple({kValueAny, kValueAny, kValueAny}),
                    kNone,
                    {1, 3, -1, -1, -1},
                    kFloat32},
   Upsample3DParams{
     {1, 3, 8, 8, 8}, kFloat32, kNone, CreateTuple({kValueAny, kValueAny, kValueAny}), {1, 3, -1, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, 8, 8}, kFloat32, kValueAny, kNone, {1, 3, -1, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, 8, 8}, kFloat32, kNone, kValueAny, {1, 3, -1, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, -1, -1}, kFloat32, CreatePyIntTuple({4, 4, 4}), kNone, {1, 3, 4, 4, 4}, kFloat32},
   Upsample3DParams{
     {1, 3, 8, -1, -1}, kFloat32, kNone, CreateTuple({scale, scale, scale}), {1, 3, 4, -1, -1}, kFloat32},
   Upsample3DParams{
     {1, 3, 8, -1, -1}, kFloat32, CreatePyIntTuple({4, kValueAny, kValueAny}), kNone, {1, 3, 4, -1, -1}, kFloat32},
   Upsample3DParams{
     {1, 3, 8, -1, -1}, kFloat32, kNone, CreateTuple({scale, kValueAny, kValueAny}), {1, 3, 4, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, -1, -1},
                    kFloat32,
                    CreatePyIntTuple({kValueAny, kValueAny, kValueAny}),
                    kNone,
                    {1, 3, -1, -1, -1},
                    kFloat32},
   Upsample3DParams{
     {1, 3, 8, -1, -1}, kFloat32, kNone, CreateTuple({kValueAny, kValueAny, kValueAny}), {1, 3, -1, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, -1, -1}, kFloat32, kValueAny, kNone, {1, 3, -1, -1, -1}, kFloat32},
   Upsample3DParams{{1, 3, 8, -1, -1}, kFloat32, kNone, kValueAny, {1, 3, -1, -1, -1}, kFloat32},
   Upsample3DParams{{-2}, kFloat32, CreatePyIntTuple({4, 4, 4}), kNone, {-1, -1, 4, 4, 4}, kFloat32},
   Upsample3DParams{{-2}, kFloat32, kNone, CreateTuple({scale, scale, scale}), {-1, -1, -1, -1, -1}, kFloat32},
   Upsample3DParams{
     {-2}, kFloat32, CreatePyIntTuple({kValueAny, kValueAny, kValueAny}), kNone, {-1, -1, -1, -1, -1}, kFloat32},
   Upsample3DParams{
     {-2}, kFloat32, kNone, CreateTuple({kValueAny, kValueAny, kValueAny}), {-1, -1, -1, -1, -1}, kFloat32},
   Upsample3DParams{{-2}, kFloat32, kValueAny, kNone, {-1, -1, -1, -1, -1}, kFloat32},
   Upsample3DParams{{-2}, kFloat32, kNone, kValueAny, {-1, -1, -1, -1, -1}, kFloat32}});
}  // namespace

INSTANTIATE_TEST_CASE_P(TestUpsampleNearest3DGroup, TestUpsample3D,
                        testing::Combine(testing::ValuesIn({kNameUpsampleNearest3D}), UpsampleDynTestCase));
INSTANTIATE_TEST_CASE_P(TestUpsampleTrilinear3DGroup, TestUpsample3D,
                        testing::Combine(testing::ValuesIn({kNameUpsampleTrilinear3D}), UpsampleDynTestCase));
}  // namespace ops
}  // namespace mindspore
