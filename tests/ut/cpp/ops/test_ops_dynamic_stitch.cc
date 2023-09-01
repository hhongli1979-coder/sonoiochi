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

#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "ops/ops_func_impl/dynamic_stitch.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DynamicStitchShape {
  std::vector<std::vector<int64_t>> indices;
  bool dyn_shape;
  std::vector<ShapeVector> indices_shape;
  std::vector<ShapeVector> data_shape;
  ShapeVector out_shape;
};

struct DynamicStitchDType {
  std::vector<TypePtr> indices_dtype;
  std::vector<TypePtr> data_dtype;
  TypePtr out_dtype;
};

class TestDynamicStitch : public TestOps,
                          public testing::WithParamInterface<std::tuple<DynamicStitchShape, DynamicStitchDType>> {};

TEST_P(TestDynamicStitch, dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());
  auto dynamic_stitch_func_impl = std::make_shared<DynamicStitchFuncImpl>();
  auto prim = std::make_shared<Primitive>("DynamicStitch");

  size_t size = shape_param.indices.size();
  std::vector<abstract::AbstractBasePtr> tuple_tensor_value;

  for (int i = 0; i < size; ++i) {
    abstract::AbstractBasePtr indice;
    if (shape_param.dyn_shape) {
      indice = std::make_shared<abstract::AbstractTensor>(dtype_param.indices_dtype[i], shape_param.indices_shape[i]);
      indice->set_value(kValueAny);
    } else {
      auto indice_tensor = std::make_shared<tensor::Tensor>(shape_param.indices[i]);
      indice = std::make_shared<abstract::AbstractTensor>(indice_tensor);
      indice->set_value(indice_tensor);
    }
    tuple_tensor_value.push_back(std::move(indice));
  }
  auto indices = std::make_shared<abstract::AbstractTuple>(tuple_tensor_value);

  auto data_shape = shape_param.data_shape;
  auto data_dtype = dtype_param.data_dtype;
  std::vector<AbstractBasePtr> data_shape_tuple;
  for (int i = 0; i < data_shape.size(); ++i) {
    auto datai = std::make_shared<abstract::AbstractTensor>(data_dtype[i], data_shape[i]);
    ASSERT_NE(datai, nullptr);
    data_shape_tuple.push_back(std::move(datai));
  }
  AbstractBasePtr data = std::make_shared<abstract::AbstractTuple>(data_shape_tuple);

  auto expect_shape = std::make_shared<abstract::Shape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_dtype);

  auto infer_shape = dynamic_stitch_func_impl->InferShape(prim, {indices, data});
  ASSERT_NE(infer_shape, nullptr);
  ASSERT_TRUE(*infer_shape == *expect_shape);
  auto infer_dtype = dynamic_stitch_func_impl->InferType(prim, {indices, data});
  ASSERT_NE(infer_dtype, nullptr);
  ASSERT_TRUE(*infer_dtype == *expect_dtype);
}

auto DynamicStitchDynTestCase = testing::ValuesIn({
  DynamicStitchShape{{{2}, {0, 1}}, false, {{1}, {2}}, {{1, 2}, {2, 2}}, {3, 2}},
  DynamicStitchShape{{{2}, {0, 1}}, true, {{1}, {2}}, {{1, 2}, {2, 2}}, {-1, 2}},
  DynamicStitchShape{{{2}, {0, 1}}, false, {{1}, {2}}, {{-1, 2}, {2, 2}}, {3, -1}},
  DynamicStitchShape{{{2}, {0, 1}}, false, {{1}, {2}}, {{-2}, {2, 2}}, {-2}},
  DynamicStitchShape{{{2}, {0, 1}}, true, {{-2}, {-2}}, {{1, 2}, {1, 2}}, {-2}},
});

auto DynamicStitchDTypeTestCase = testing::ValuesIn({
  DynamicStitchDType{{kInt32, kInt32}, {kFloat16, kFloat16}, kFloat16},
  DynamicStitchDType{{kInt32, kInt32}, {kFloat32, kFloat32}, kFloat32},
  DynamicStitchDType{{kInt32, kInt32}, {kFloat64, kFloat64}, kFloat64},
});

INSTANTIATE_TEST_CASE_P(TestDynamicStitchGroup, TestDynamicStitch,
                        testing::Combine(DynamicStitchDynTestCase, DynamicStitchDTypeTestCase));
}  // namespace ops
}  // namespace mindspore