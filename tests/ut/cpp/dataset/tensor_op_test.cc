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
#include "common/common.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "utils/log_adapter.h"

using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::INFO;

class MindDataTestTensorOp : public UT::Common {
 protected:
  MindDataTestTensorOp() {}
};

TEST_F(MindDataTestTensorOp, TestOp) {
  MS_LOG(INFO) << "Doing MindDataTestTensorOp-TestOp.";

  std::unique_ptr<TensorOp> op(new TensorOp());
  std::string op_name = op->Name();

  ASSERT_TRUE(op_name == "TensorOp");
}
