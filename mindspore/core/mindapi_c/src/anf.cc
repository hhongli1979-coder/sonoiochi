/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "mindapi_c/ir/anf.h"
#include "mindapi_c/src/helper.h"
#include "ir/anf.h"

using ParameterImpl = mindspore::Parameter;
using ValueNodeImpl = mindspore::ValueNode;
using ValueImpl = mindspore::Value;

STATUS MSParameterSetName(ParameterHandle parameter, const char *name) {
  if (parameter == nullptr || name == nullptr) {
    MS_LOG(ERROR) << "Input Handle [parameter] or [name] are nullptr.";
    return RET_NULL_PTR;
  }
  auto param = GetSrcPtr<ParameterImpl>(parameter);
  param->set_name(name);
  return RET_OK;
}

STATUS MSParameterName(ParameterHandle parameter, char *str_buf, size_t buf_size) {
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "Input Handle [parameter] is nullptr.";
    return RET_NULL_PTR;
  }
  auto param = GetSrcPtr<ParameterImpl>(parameter);
  auto name = param->name();
  size_t valid_size = name.size() < buf_size - 1 ? name.size() : buf_size - 1; 
  for (size_t i = 0; i < valid_size; i++) {
    str_buf[i] = name.c_str()[i];
  }
  str_buf[valid_size] = '\0';
  return RET_OK;
}

ValueNodeHandle MSValueNode(ResMgrHandle res_mgr, Handle value) {
  if (res_mgr == nullptr || value == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [value] are nullptr.";
    return nullptr;
  }
  auto val = GetSrcPtr<ValueImpl>(value);
  auto value_node = std::make_shared<ValueNodeImpl>(val);
  return WrapSrcPtr(res_mgr, value_node);
}