/**

Copyright 2023 Huawei Technologies Co., Ltd
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/
#include <vector>
#include <memory>
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/dshape.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "infer/ops_func_impl/free_device.h"
namespace mindspore{
namespace ops{

struct FreeDeviceParams {
    ShapeVector x_shape;
    TypePtr x_type;
    TypePtr output_type;
};

class TestFreeDevice : public TestOps, public testing::WithParamInterface {};

TEST_P(TestFreeDevice, dyn_shape) {
    const auto &param = GetParam();
    auto x = std::make_sharedabstract::AbstractTensor(param.x_type, param.x_shape);

    auto expect_type = param.output_type;

    FreeDeviceFuncImpl free_device_func_impl;
    auto prim = std::make_shared<Primitive>("FreeDevice");

    auto real_dtype = free_device_func_impl.InferType(prim, {x});
    ASSERT_TRUE(*real_dtype == *expect_type);
}

INSTANTIATE_TEST_CASE_P(
    TestFreeDevice,TestFreeDevice,
    testing::Values(FreeDeviceParams{{3,4,5},kFloat32,kBool},   
    FreeDeviceParams{{2,3,4},kFloat16,kBool},
    FreeDeviceParams{{-3,4,5},kBFloat16,kBool},
    FreeDeviceParams{{1,2,3,4,5},kFloat32,kBool},
    FreeDeviceParams{{-1,-2,-3,4,5},kFloat16,kBool},
    FreeDeviceParams{{3,4},kBFloat16,kBool}));
}//namespace ops
}//namespace mindspore