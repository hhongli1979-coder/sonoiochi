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

#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore::ops {
SimpleInfer &SimpleInfer::Instance() noexcept {
  static SimpleInfer instance;
  return instance;
}

ops::OpFuncImplPtr SimpleInfer::GetFunc(const string &op_name) {
  auto iter = simple_infer_fun_.find(op_name);
  if (iter == simple_infer_fun_.end()) {
    return nullptr;
  }
  return iter->second;
}

void SimpleInfer::Register(const std::string &op_name, ops::OpFuncImplPtr &&func) {
  MS_LOG(DEBUG) << "Reg simple infer for op " << op_name;
  auto ret = simple_infer_fun_.try_emplace(op_name, func);
  if (!ret.second) {
    MS_LOG(WARNING) << "Duplicate simpler infer for " << op_name;
  }
}
}  // namespace mindspore::ops
