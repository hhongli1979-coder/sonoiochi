/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/kernels/ir/vision/example_ir.h"

#include "minddata/dataset/kernels/image/example_op.h"
#include "minddata/dataset/kernels/ir/validators.h"
#include "minddata/dataset/util/validators.h"

namespace mindspore {
namespace dataset {
namespace vision {
// ExampleOperation
ExampleOperation::ExampleOperation(int32_t param_a, float param_b, const std::string &param_c,
                                   const std::vector<int32_t> &param_d)
    : param_a_(param_a), param_b_(param_b), param_c_(param_c), param_d_(param_d) {}

std::string ExampleOperation::Name() const { return kExampleOperation; }

Status ExampleOperation::ValidateParams() {
  // Todo: do some param validation using methods in validators.h
  RETURN_IF_NOT_OK(ValidateScalar("Example", "param_a", param_a_, {0, 255}));
  RETURN_IF_NOT_OK(ValidateScalar("Example", "param_b", param_b_, {0.0, 50.0}, false, true));
  CHECK_FAIL_RETURN_SYNTAX_ERROR(!param_c_.empty(), "Example: param_c can not be an empty string.");
  const size_t kTargetSize = 2;
  CHECK_FAIL_RETURN_SYNTAX_ERROR(
    param_d_.empty() || param_d_.size() == kTargetSize,
    "Example: param_d should be empty or in length of 2, but got: " + std::to_string(param_d_.size()));
  return Status::OK();
}

std::shared_ptr<TensorOp> ExampleOperation::Build() {
  // Todo: you can do some param conversion here if needed
  return std::make_shared<ExampleOp>(param_a_, param_b_, param_c_, param_d_);
}

Status ExampleOperation::to_json(nlohmann::json *out_json) {
  nlohmann::json args;
  args["param_a"] = param_a_;
  args["param_b"] = param_b_;
  args["param_c"] = param_c_;
  args["param_d"] = param_d_;
  *out_json = args;
  return Status::OK();
}

Status ExampleOperation::from_json(nlohmann::json op_params, std::shared_ptr<TensorOperation> *operation) {
  RETURN_IF_NOT_OK(ValidateParamInJson(op_params, "param_a", kExampleOperation));
  RETURN_IF_NOT_OK(ValidateParamInJson(op_params, "param_b", kExampleOperation));
  RETURN_IF_NOT_OK(ValidateParamInJson(op_params, "param_c", kExampleOperation));
  RETURN_IF_NOT_OK(ValidateParamInJson(op_params, "param_d", kExampleOperation));
  int32_t param_a = op_params["param_a"];
  float param_b = op_params["param_b"];
  std::string param_c = op_params["param_c"];
  std::vector<int32_t> param_d = op_params["param_d"];
  *operation = std::make_shared<vision::ExampleOperation>(param_a, param_b, param_c, param_d);
  return Status::OK();
}
}  // namespace vision
}  // namespace dataset
}  // namespace mindspore
