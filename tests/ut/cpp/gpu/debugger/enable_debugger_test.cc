/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "common/common_test.h"
#include "utils/log_adapter.h"

using mindspore::MsLogLevel::INFO;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;

class DebuggerTestEnable : public UT::Common {
 public:
  DebuggerTestEnable() {}
};

TEST_F(DebuggerTestEnable, TestEnable) {
  MS_LOG(INFO) << "Testing Debugger Enable";
  EXPECT_TRUE(1 == 1);
  MS_LOG(INFO) << "testEnable end.";
}
