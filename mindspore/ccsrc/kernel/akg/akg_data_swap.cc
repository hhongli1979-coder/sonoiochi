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

#include <tvm/node/serialization.h>
#include "akg/build_module.h"

namespace mindspore {
namespace kernel {

#if 0
void DeleteFunc(void* ptr) {
  auto tmp = static_cast<::akg::BuildRst*>(ptr);
  delete tmp;
}

std::shared_ptr<void> GetCompileObj(const std::string& file_name) {
  auto obj = ::ktvm::LoadJSON(file_name);
  auto br = ::ktvm::runtime::Downcast<::akg::BuildRst>(obj);
  auto ptr = new ::akg::BuildRst();
  *ptr = br;
  return std::shared_ptr<void>(ptr, DeleteFunc);
}
#endif
}  // namespace kernel
}  // namespace mindspore
