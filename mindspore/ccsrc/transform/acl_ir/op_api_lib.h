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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_OP_API_lib_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_OP_API_lib_H_

#include <dlfcn.h>
#include <vector>
#include <functional>
#include <string>
#include <utility>
#include <unordered_map>
#include <fstream>
#include <regex>
#include "acl/acl_base.h"
#include "acl/acl.h"
#include "transform/symbol/symbol_utils.h"
#include "include/backend/visible.h"

namespace mindspore::transform {
class BACKEND_EXPORT OpApiLib {
 public:
  static OpApiLib &GetInstance();
  void *GetOpApiFunc(const char *api_name);
  std::string OpApiLibPath();

 private:
  OpApiLib() = default;
  ~OpApiLib() = default;
  void LoadOpApiLib();
  std::vector<std::pair<void *, std::string>> opapi_lib_handle_{};
};

}  // namespace mindspore::transform
#endif
