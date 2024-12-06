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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_CONVERT_TYPE_CONVERT_TYPES_COMMON_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_CONVERT_TYPE_CONVERT_TYPES_COMMON_H_

#include <vector>
#include <string>
#include <utility>
#include "acl/acl_base.h"
#include "custom/visible.h"
#include "transform/acl_ir/convert_utils.h"

namespace mindspore::transform {

enum class ConvertLog { DEBUG, INFO, WARNING, ERROR, EXCEPTION };
class BACKEND_API ConvertTypesUtils {
 public:
  static aclIntArray *CreateIntArray(const std::vector<int64_t> &val) {
    static const auto aclCreateIntArray = GET_OP_API_FUNC(aclCreateIntArray);
    if (aclCreateIntArray == nullptr) {
      ConvertTypesUtils::PrintLog("Failed to get `aclCreateIntArray` func.", ConvertLog::EXCEPTION);
    }
    return aclCreateIntArray(val.data(), val.size());
  }

  static aclBoolArray *CreateBoolArray(const std::vector<uint8_t> &val) {
    static const auto aclCreateBoolArray = GET_OP_API_FUNC(aclCreateBoolArray);
    if (aclCreateBoolArray == nullptr) {
      ConvertTypesUtils::PrintLog("Failed to get `aclCreateBoolArray` func.", ConvertLog::EXCEPTION);
    }
    return aclCreateBoolArray(reinterpret_cast<const bool *>(val.data()), val.size());
  }

  static aclFloatArray *CreateFloatArray(const std::vector<float> &val) {
    static const auto aclCreateFloatArray = GET_OP_API_FUNC(aclCreateFloatArray);
    if (aclCreateFloatArray == nullptr) {
      ConvertTypesUtils::PrintLog("Failed to get `aclCreateFloatArray` func.", ConvertLog::EXCEPTION);
    }
    return aclCreateFloatArray(val.data(), val.size());
  }

  static void PrintLog(std::string, ConvertLog level);
};

inline aclIntArray *ConvertType(const std::vector<int64_t> &int_array) {
  if (int_array.empty()) {
    ConvertTypesUtils::PrintLog("int array is empty!", ConvertLog::DEBUG);
  }
  return ConvertTypesUtils::CreateIntArray(int_array);
}

inline aclIntArray *ConvertType(const std::pair<std::vector<int64_t>, bool> &int_array_pair) {
  return ConvertType(int_array_pair.first);
}

inline aclFloatArray *ConvertType(const std::vector<float> &float_array) {
  if (float_array.empty()) {
    ConvertTypesUtils::PrintLog("float array is empty!", ConvertLog::ERROR);
  }
  return ConvertTypesUtils::CreateFloatArray(float_array);
}

inline aclBoolArray *ConvertType(const std::vector<uint8_t> &bool_array) {
  if (bool_array.empty()) {
    ConvertTypesUtils::PrintLog("bool array is empty!", ConvertLog::ERROR);
  }
  return ConvertTypesUtils::CreateBoolArray(bool_array);
}

inline const char *ConvertType(const std::string &value) { return value.c_str(); }

template <typename T, typename = std::enable_if_t<std::is_scalar_v<T>>>
T ConvertType(T value) {
  return value;
}

}  // namespace mindspore::transform

#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_CONVERT_TYPE_CONVERT_TYPES_COMMON_H_
