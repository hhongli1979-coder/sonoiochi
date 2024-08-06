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

#include "transform/acl_ir/op_api_exec.h"
#include "common/common_test.h"

namespace mindspore {
namespace transform {

class TestOpApiExec : public UT::Common {
 public:
  TestOpApiExec() {}
};

TEST_F(TestOpApiExec, TestGetAscendDefaultCustomPath) {
  std::vector<std::string> cust_path;
  // GetAscendDefaultCustomPath(&cust_path);
}
}  // namespace transform
}  // namespace mindspore
