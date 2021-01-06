/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "c_ops/gather.h"
#include "ir/dtype/type.h"
#include "ir/value.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
class TestGather : public UT::Common {
 public:
  TestGather() {}
  void SetUp() {}
  void TearDown() {}
};

TEST_F(TestGather, test_gather) {
  auto gather = std::make_shared<Gather>();
  gather->Init();
  auto tensor_x = std::make_shared<tensor::Tensor>(kNumberTypeInt32, std::vector<int64_t>{2, 2});
  auto tensor_data = reinterpret_cast<int *>(tensor_x->data_c());
  *tensor_data = 1;
  tensor_data++;
  *tensor_data = 1;
  tensor_data++;
  *tensor_data = 1;
  tensor_data++;
  *tensor_data = 1;
  tensor_data++;
  auto tensor_y = TensorConstructUtils::CreateOnesTensor(kNumberTypeFloat32, std::vector<int64_t>{2, 2});
  auto check = tensor_x->ValueEqual(*tensor_y);
  EXPECT_EQ(check, true);
}
}
