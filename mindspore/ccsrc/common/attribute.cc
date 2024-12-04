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

#include "include/common/attribute.h"

namespace mindspore {
namespace attribute {
namespace {
bool IsNestedSequenceAbstract(const AbstractBasePtr &abs) {
  if (!abs->isa<abstract::AbstractSequence>()) {
    return false;
  }
  auto abs_seq = abs->cast<abstract::AbstractSequencePtr>();
  const auto &elements = abs_seq->elements();
  return std::any_of(elements.begin(), elements.end(), [](const AbstractBasePtr &e) {
    return e->isa<abstract::AbstractSequence>() || e->isa<abstract::AbstractDictionary>();
  });
}
bool CheckAttributeAbstractElementValid(const AbstractBasePtr &abs) {
  if (abs->isa<abstract::AbstractTensor>()) {
    return !abs->isa<abstract::AbstractRefTensor>();
  }
  if (abs->isa<abstract::AbstractScalar>()) {
    auto type = abs->BuildType();
    return type->isa<Number>() || type->isa<None>() || type->isa<String>();
  }
  return false;
}
}
void StoreToObjectMap(const std::string &key, const py::object &object) {
  py::module mod = python_adapter::GetPyModule(kObjectUtilsPath);
  constexpr auto set_local_variable = "_add_object_to_object_map";
  (void)python_adapter::CallPyModFn(mod, set_local_variable, key, object);
}

bool CheckKeyInObjectMap(const std::string &key) {
  py::module mod = python_adapter::GetPyModule(kObjectUtilsPath);
  constexpr auto set_local_variable = "_object_map_has_key";
  auto check = python_adapter::CallPyModFn(mod, set_local_variable, key);
  if (check.ptr() == nullptr) {
    MS_LOG(EXCEPTION) << "Failed to call _object_map_has_key with key: " << key;
  }
  return py::bool_(check);
}

py::object GetObjectByKey(const std::string &key) {
  if (!CheckKeyInObjectMap(key)) {
    MS_LOG(EXCEPTION) << "Key " << key << " is not in ObjectMap.";
  }
  py::module mod = python_adapter::GetPyModule(kObjectUtilsPath);
  constexpr auto get_local_variable = "_get_object_from_object_map";
  return python_adapter::CallPyModFn(mod, get_local_variable, key);
}

std::string GetAttributeNameFromAbstract(const abstract::AbstractBase *abs) {
  MS_EXCEPTION_IF_NULL(abs);
  auto abs_value = abs->BuildValue();
  if (!abs_value->isa<StringImm>()) {
    MS_LOG(EXCEPTION) << "Can not get attribute name from abstract: " << abs->ToString();
  }
  return abs_value->cast<StringImmPtr>()->value();
}

std::string PyObjectToString(const py::object &object) {
  std::stringstream ss;
  ss << object.ptr();
  return ss.str();
}

std::string GenerateAttrGradKey(const py::object &object, const std::string &attr_name) {
  const auto &object_str = PyObjectToString(object);
  return kAttrGradPrefix + object_str + "_" + attr_name;
}

bool CheckAttributeAbstractValid(const AbstractBasePtr &abs) {
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractDictionary>()) {
    return false;
  }
  if (IsNestedSequenceAbstract(abs)) {
    return false;
  }
  if (abs->isa<abstract::AbstractSequence>()) {
    auto abs_seq = abs->cast<abstract::AbstractSequencePtr>();
    const auto &elements = abs_seq->elements();
    return std::all_of(elements.begin(), elements.end(),
                       [](const auto &e) { return CheckAttributeAbstractElementValid(e); });
  }
  return CheckAttributeAbstractElementValid(abs);
}
}  // namespace attribute
}  // namespace mindspore