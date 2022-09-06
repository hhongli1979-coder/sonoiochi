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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_OP_OP_RUNNER_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_OP_OP_RUNNER_H_

#include <vector>
#include <memory>
#include <string>
#include "runtime/pynative/op/op_compiler.h"
#include "runtime/pynative/op/op_task.h"

namespace mindspore {
namespace pynative {
class OpRunner {
 public:
  void RunOpImpl(bool single_op_cache_hit, const OpCompilerInfoPtr &op_compiler_info,
                 const session::BackendOpRunInfoPtr &op_run_info, VectorRef *outputs);

  void set_tensor_ref_count(const mindspore::HashMap<std::string, size_t> &tensor_ref_count) {
    tensor_ref_count_ = tensor_ref_count;
  }

 private:
  void ReleaseForwardOpOutput(const std::vector<tensor::TensorPtr> &input_tensors);
  void OpRunCallback(const std::shared_ptr<runtime::OpTaskContext> &context);
  void DispatchOpTask(bool single_op_cache_hit, VectorRef *outputs, const OpCompilerInfoPtr &op_compiler_info,
                      const session::BackendOpRunInfoPtr &op_run_info);

  mindspore::HashMap<std::string, size_t> tensor_ref_count_;
};
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_OP_OP_RUNNER_H_
