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

#include "utils/py_exception.h"

namespace mindspore {
MsPyException::MsPyException(ExceptionType exception_type, std::string error_info)
    : exception_type_(exception_type), error_info_(std::move(error_info)) {}

ExceptionType MsPyException::exception_type() const { return exception_type_; }
const std::string &MsPyException::error_info() const { return error_info_; }
}  // namespace mindspore
