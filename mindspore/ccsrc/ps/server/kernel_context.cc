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

#include "ps/server/kernel_context.h"
#include <string>

namespace mindspore {
namespace ps {
void KernelContext::remove_value(const std::string &name) {
  if (ctx_.count(name) != 0) {
    ctx_.erase(ctx_.find(name));
  }
}

bool KernelContext::has_value(const std::string &name) { return ctx_.count(name) != 0; }

void KernelContext::set_curr_iter_num(size_t num) { curr_iter_num_ = num; }

size_t KernelContext::curr_iter_num() { return curr_iter_num_; }
}  // namespace ps
}  // namespace mindspore
