/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CORE_INCLUDE_UTILS_PY_EXCEPTION_H_
#define MINDSPORE_MINDSPORE_CORE_INCLUDE_UTILS_PY_EXCEPTION_H_

#include <exception>
#include "utils/log_adapter.h"
#include "mindapi/base/macros.h"
namespace mindspore {
class MS_CORE_API MsPyException : public std::exception {
 public:
  MsPyException(ExceptionType exception_type, std::string error_info);

  inline ExceptionType exception_type() const;
  inline const std::string &error_info() const;

 private:
  ExceptionType exception_type_;
  std::string error_info_;
};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CORE_INCLUDE_UTILS_PY_EXCEPTION_H_
