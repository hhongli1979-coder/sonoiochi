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

#ifndef MINDSPORE_CCSRC_INCLUDE_COMMON_ATTRIBUTE_H_
#define MINDSPORE_CCSRC_INCLUDE_COMMON_ATTRIBUTE_H_

#include <memory>
#include <string>
#include <vector>
#include <unordered_map>

#include "ir/anf.h"
#include "ir/dtype/type.h"
#include "abstract/abstract_value.h"
#include "include/common/utils/python_adapter.h"
#include "pipeline/jit/ps/parse/resolve.h"

namespace mindspore {
namespace attribute {
constexpr auto kPythonObjectResult = "python_object_result";
constexpr auto kObjectUtilsPath = "mindspore.common._object_utils";
constexpr auto kAttrGradPrefix = "__inner_attr_grad_";
// Store python object to object map with input key.
COMMON_EXPORT void StoreToObjectMap(const std::string &key, const py::object &object);
// Check whether object map contains input key element.
COMMON_EXPORT bool CheckKeyInObjectMap(const std::string &key);
// Get python object from object map by key.
COMMON_EXPORT py::object GetObjectByKey(const std::string &key);
// Get attribute name from inputs abstract.
COMMON_EXPORT std::string GetAttributeNameFromAbstract(const abstract::AbstractBase *abs);
// Convert python object to string. TODO: have same function in fallback.h
COMMON_EXPORT std::string PyObjectToString(const py::object &object);
// Generate key to store grad for attribute.
COMMON_EXPORT std::string GenerateAttrGradKey(const py::object &object, const std::string &attr_name);
// Check valid attribute for setattr.
COMMON_EXPORT bool CheckAttributeAbstractValid(const AbstractBasePtr &abs);
}  // namespace attribute
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_COMMON_ATTRIBUTE_H_
