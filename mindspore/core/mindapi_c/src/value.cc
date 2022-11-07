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

#include "mindapi_c/ir/value.h"
#include "mindapi_c/src/helper.h"
#include "ir/value.h"
#include "mindapi_c/src/resource_manager.h"

using ValueImpl = mindspore::Value;
using ValueTupleImpl = mindspore::ValueTuple;
using StringImmImpl = mindspore::StringImm;
using BoolImmImpl = mindspore::BoolImm;
using Int8ImmImpl = mindspore::Int8Imm;
using Int16ImmImpl = mindspore::Int16Imm;
using Int32ImmImpl = mindspore::Int32Imm;
using Int64ImmImpl = mindspore::Int64Imm;
using UInt8ImmImpl = mindspore::UInt8Imm;
using FP32ImmImpl = mindspore::FP32Imm;

ValueHandle MSMakeValueTuple(ResMgrHandle res_mgr, const ValueHandle elements[], const size_t nums_input) {
  if (res_mgr == nullptr || elements == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  std::vector<mindspore::ValuePtr> value_inputs_vec;
  for (size_t i = 0; i < nums_input; i++) {
    value_inputs_vec.push_back(GetSrcPtr<ValueImpl>(elements[i]));
  }

  mindspore::ValuePtr value_node = nullptr;
  try {
    value_node = std::make_shared<ValueTupleImpl>(value_inputs_vec);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph create CNode failed. Error info: " << e.what();
    return nullptr;
  }
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueBool(ResMgrHandle res_mgr, const bool v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<BoolImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueString(ResMgrHandle res_mgr, const char *input_str) {
  if (res_mgr == nullptr || input_str == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [input_str] is nullptr.";
    return nullptr;
  }
  std::string str_value(v);
  auto value_node = std::make_shared<StringImmImpl>(str_value);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueFloat32(ResMgrHandle res_mgr, const float v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<FP32ImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueUInt8(ResMgrHandle res_mgr, const __UINT8_TYPE__ v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<UInt8ImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueInt8(ResMgrHandle res_mgr, const __INT8_TYPE__ v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<Int8ImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueInt16(ResMgrHandle res_mgr, const __INT16_TYPE__ v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<Int16ImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueInt32(ResMgrHandle res_mgr, const __INT32_TYPE__ v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<Int32ImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

ValueHandle MSMakeValueInt64(ResMgrHandle res_mgr, const __INT64_TYPE__ v) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto value_node = std::make_shared<Int64ImmImpl>(v);
  return WrapSrcPtr(res_mgr, value_node);
}

__INT64_TYPE__ MSGetValueInt64(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::Int64ImmPtr value_node;
  try {
    value_node = GetSrcPtr<Int64ImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

__INT32_TYPE__ MSGetValueInt32(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::Int32ImmPtr value_node;
  try {
    value_node = GetSrcPtr<Int32ImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

__INT16_TYPE__ MSGetValueInt16(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::Int16ImmPtr value_node;
  try {
    value_node = GetSrcPtr<Int16ImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

__INT8_TYPE__ MSGetValueInt8(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::Int8ImmPtr value_node;
  try {
    value_node = GetSrcPtr<Int8ImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

__UINT8_TYPE__ MSGetValueUInt8(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::UInt8ImmPtr value_node;
  try {
    value_node = GetSrcPtr<UInt8ImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

float MSGetValueFloat(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::FP32ImmPtr value_node;
  try {
    value_node = GetSrcPtr<FP32ImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

bool MSGetValueBool(const ValueHandle value, STATUS *error) {
  if (value == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  mindspore::BoolImmPtr value_node;
  try {
    value_node = GetSrcPtr<BoolImmImpl>(value);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  return value_node->value();
}

STATUS MSGetValueString(const ValueHandle value, char *des, const size_t str_size) {
  if (value == nullptr || des == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] or [des] is nullptr.";
    return RET_NULL_PTR;
  }

  mindspore::StringImmPtr value_node;
  std::string retrived_str;
  try {
    value_node = GetSrcPtr<StringImmImpl>(value);
    retrived_str = value_node->ToString();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    return RET_ERROR;
  }

  strcpy(des, retrived_str.substr(0, str_size).c_str());

  return RET_OK;
}

STATUS MSGetValueTuple(ResMgrHandle res_mgr, const ValueHandle value, ValueHandle elements[]) {
  if (value == nullptr || elements == nullptr || res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] or [elements] or [res_mgr] is nullptr.";
    return RET_NULL_PTR;
  }

  mindspore::ValueTuplePtr value_node;
  std::vector<mindspore::ValuePtr> value_inputs_vec;
  try {
    value_node = GetSrcPtr<ValueTupleImpl>(value);
    value_inputs_vec = value_node->value();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    return RET_ERROR;
  }

  size_t vec_size = value_inputs_vec.size();
  for (size_t i = 0; i < vec_size; i++) {
    elements[i] = WrapSrcPtr(res_mgr, value_inputs_vec[i]);
  }

  return RET_OK;
}

size_t MSGetValueTuplenNum(const ValueHandle value) {
  if (value == nullptr) {
    MS_LOG(ERROR) << "Input Handle [value] is nullptr.";
    return RET_NULL_PTR;
  }

  mindspore::ValueTuplePtr value_node;
  std::vector<mindspore::ValuePtr> value_inputs_vec;
  try {
    value_node = GetSrcPtr<ValueTupleImpl>(value);
    value_inputs_vec = value_node->value();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    return RET_ERROR;
  }

  return value_inputs_vec.size();
}
