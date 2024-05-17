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

#include "kernel/pyboost/op_runner.h"
#include "kernel/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void OpRunner::CreateOutputTensorBySimpleInfer() {
  MS_LOG(DEBUG) << "Op " << primitive_->name() << " infer by simple, get output "
                << ValueSimpleInfoToString(*output_value_simple_info_);
  PyBoostUtils::CreateOutputTensor(output_value_simple_info_, &outputs_);
}

void OpRunner::CreateOutputTensorByInfer() {
  output_abs_ = PyBoostUtils::InferByOpDef(primitive_, input_abs_);
  MS_EXCEPTION_IF_NULL(output_abs_);
  MS_LOG(DEBUG) << "PyBoost infer by abstract, get output " << output_abs_->ToString();
  PyBoostUtils::CreateOutputTensor(output_abs_, &outputs_);
  AbstractConvertFunc::CacheAbstract(output_abs_);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
