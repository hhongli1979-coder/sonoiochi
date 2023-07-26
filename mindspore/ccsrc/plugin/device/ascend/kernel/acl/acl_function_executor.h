/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_ACL_ACL_FUNCTION_EXECUTOR_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_ACL_ACL_FUNCTION_EXECUTOR_H_
#include <vector>
#include <memory>
#include <map>
#include <string>
#include "ops/base_operator.h"
#include "transform/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {
using TensorParams = transform::TensorParams;

class AclFunctionExecutor  {
 public:
  AclFunctionExecutor() {
    if (converter_ == nullptr) {
      converter_ = std::make_shared<transform::AclConverter>();
    }
  }

  AclFunctionExecutor(const std::string &kernel_name) {
    if (converter_ == nullptr) {
      converter_ = std::make_shared<transform::AclConverter>();
    }
    kernel_name_ = kernel_name;
  }

  ~AclFunctionExecutor() = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

  void PackageInput(const size_t idx, const std::string &format, ShapeVector *shape);
  void PackageOutput(const size_t idx, const ShapeVector &shape);

 protected:
  std::string DebugString() const;

 private:
  std::vector<TensorParams> input_params_;
  std::vector<TensorParams> output_params_;
  
  std::string kernel_name_;
};

using AclFunctionExecutorPtr = std::shared_ptr<AclFunctionExecutor>;
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_ACL_ACL_FUNCTION_EXECUTOR_H_
