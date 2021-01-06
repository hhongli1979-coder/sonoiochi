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
  MS_EXCEPTION_IF_NULL(tensor_x);
  auto tensor_x_data = reinterpret_cast<int *>(tensor_x->data_c());
  *tensor_x_data = 1;
  tensor_x_data++;
  *tensor_x_data = 2;
  tensor_x_data++;
  *tensor_x_data = 3;
  tensor_x_data++;
  *tensor_x_data = 4;
  tensor_x_data++;
  auto index = std::make_shared<tensor::Tensor>(kNumberTypeInt32, std::vector<int64_t>{2, 2});
  MS_EXCEPTION_IF_NULL(index);
  auto index_data = reinterpret_cast<int *>(index->data_c());
  *index_data = 0;
  index_data++;
  *index_data = 0;
  index_data++;
  *index_data = 1;
  index_data++;
  *index_data = 0;
  index_data++;
  auto dim = std::make_shared<tensor::Tensor>(kNumberTypeInt32, std::vector<int64_t>{1});
  MS_EXCEPTION_IF_NULL(dim);
  auto dim_data = reinterpret_cast<int *>(tensor_x->data_c());
  *dim_data = 1;
  auto abstract = gather->Infer({tensor_x->ToAbstract(), dim->ToAbstract(), index->ToAbstract()});
}
}
