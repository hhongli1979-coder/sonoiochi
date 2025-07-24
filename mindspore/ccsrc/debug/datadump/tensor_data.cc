/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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
#include "include/backend/debug/tensor_data.h"

namespace mindspore {
TensorData::TensorData(const TensorData &obj) {
  MS_LOG(INFO) << "Copy Constructor";
  this->name_ = obj.name_;
  this->execution_order_ = obj.execution_order_;
  this->slot_ = obj.slot_;
  this->size_ = obj.size_;
  this->data_type_ = obj.data_type_;
  this->data_type_size_ = obj.data_type_size_;
  this->shape_ = obj.shape_;
  this->iteration_ = obj.iteration_;
  this->prev_iteration_ = obj.prev_iteration_;
  this->device_id_ = obj.device_id_;
  this->data_ptr_ = obj.data_ptr_;
  this->root_graph_id_ = obj.root_graph_id_;
  this->is_output_ = obj.is_output_;
  this->time_stamp_ = obj.time_stamp_;
  this->format_ = obj.format_;
  this->tensor_ptr_ = obj.tensor_ptr_;
}

TensorData &TensorData::operator=(const TensorData &other) {
  if (this != &other) {
    MS_LOG(INFO) << "Copy Constructor";
    this->name_ = other.name_;
    this->execution_order_ = other.execution_order_;
    this->slot_ = other.slot_;
    this->size_ = other.size_;
    this->data_type_ = other.data_type_;
    this->data_type_size_ = other.data_type_size_;
    this->shape_ = other.shape_;
    this->iteration_ = other.iteration_;
    this->prev_iteration_ = other.prev_iteration_;
    this->device_id_ = other.device_id_;
    this->data_ptr_ = other.data_ptr_;
    this->root_graph_id_ = other.root_graph_id_;
    this->is_output_ = other.is_output_;
    this->time_stamp_ = other.time_stamp_;
    this->format_ = other.format_;
    this->tensor_ptr_ = other.tensor_ptr_;
  }
  return *this;
}

void TensorData::DeleteDataPtr() noexcept {
  this->tensor_ptr_ = nullptr;
  this->data_ptr_ = nullptr;
}

uint64_t TensorData::GetNumElements() const {
  if (data_type_size_ == 0) {
    return 0;
  }
  return size_ / data_type_size_;
}

std::string TensorData::GetTypeString() const {
  const std::map<DbgDataType, std::string> kDbgDataTypeToStringMap = {
    {DT_BOOL, "bool"},         {DT_INT8, "int8"},       {DT_INT16, "int16"},     {DT_INT32, "int32"},
    {DT_INT64, "int64"},       {DT_UINT8, "uint8"},     {DT_UINT16, "uint16"},   {DT_UINT32, "uint32"},
    {DT_UINT64, "uint64"},     {DT_FLOAT16, "float16"}, {DT_FLOAT32, "float32"}, {DT_FLOAT64, "float64"},
    {DT_BFLOAT16, "bfloat16"}, {DT_INT4, "int4"},       {DT_UINT1, "uint1"}};
  auto iter_type = kDbgDataTypeToStringMap.find(data_type_);
  if (iter_type == kDbgDataTypeToStringMap.end()) {
    return std::string();
  } else {
    return iter_type->second;
  }
}

void TensorData::ConvertMsToDbgType(TypeId type) {
  switch (type) {
    case TypeId::kNumberTypeBool:
      this->data_type_ = DbgDataType::DT_BOOL;
      this->data_type_size_ = sizeof(bool);
      break;
    case TypeId::kNumberTypeInt4:
      this->data_type_ = DbgDataType::DT_INT4;
      this->data_type_size_ = INT4_SIZE;
      break;
    case TypeId::kNumberTypeInt8:
      this->data_type_ = DbgDataType::DT_INT8;
      this->data_type_size_ = sizeof(int8_t);
      break;
    case TypeId::kNumberTypeInt16:
      this->data_type_ = DbgDataType::DT_INT16;
      this->data_type_size_ = sizeof(int16_t);
      break;
    case TypeId::kNumberTypeInt32:
      this->data_type_ = DbgDataType::DT_INT32;
      this->data_type_size_ = sizeof(int32_t);
      break;
    case TypeId::kNumberTypeInt64:
      this->data_type_ = DbgDataType::DT_INT64;
      this->data_type_size_ = sizeof(int64_t);
      break;
    case TypeId::kNumberTypeUInt8:
      this->data_type_ = DbgDataType::DT_UINT8;
      this->data_type_size_ = sizeof(uint8_t);
      break;
    case TypeId::kNumberTypeUInt16:
      this->data_type_ = DbgDataType::DT_UINT16;
      this->data_type_size_ = sizeof(uint16_t);
      break;
    case TypeId::kNumberTypeUInt32:
      this->data_type_ = DbgDataType::DT_UINT32;
      this->data_type_size_ = sizeof(uint32_t);
      break;
    case TypeId::kNumberTypeUInt64:
      this->data_type_ = DbgDataType::DT_UINT64;
      this->data_type_size_ = sizeof(uint64_t);
      break;
    case TypeId::kNumberTypeFloat16:
      this->data_type_ = DbgDataType::DT_FLOAT16;
      this->data_type_size_ = sizeof(float16);
      break;
    case TypeId::kNumberTypeFloat32:
      this->data_type_ = DbgDataType::DT_FLOAT32;
      this->data_type_size_ = kFloat32Size;
      break;
    case TypeId::kNumberTypeFloat64:
      this->data_type_ = DbgDataType::DT_FLOAT64;
      this->data_type_size_ = kFloat64Size;
      break;
    case TypeId::kNumberTypeInt:
      this->data_type_ = DbgDataType::DT_BASE_INT;
      this->data_type_size_ = sizeof(int);
      break;
    case TypeId::kNumberTypeUInt:
      this->data_type_ = DbgDataType::DT_BASE_UINT;
      this->data_type_size_ = sizeof(uint);
      break;
    case TypeId::kNumberTypeFloat:
      this->data_type_ = DbgDataType::DT_BASE_FLOAT;
      this->data_type_size_ = sizeof(uint);
      break;
    case TypeId::kNumberTypeBFloat16:
      this->data_type_ = DbgDataType::DT_BFLOAT16;
      this->data_type_size_ = sizeof(bfloat16);
      break;
    default:
      MS_LOG(EXCEPTION) << "Unexpected type id: " << type;
  }
}

bool TensorData::ConvertNpyfStringToDbgType(const std::string &type_name) {
  if (type_name == "b1") {
    this->data_type_ = DbgDataType::DT_BOOL;
    this->data_type_size_ = sizeof(bool);
    return true;
  } else if (type_name == "i1") {
    this->data_type_ = DbgDataType::DT_INT8;
    this->data_type_size_ = sizeof(int8_t);
    return true;
  } else if (type_name == "i2") {
    this->data_type_ = DbgDataType::DT_INT16;
    this->data_type_size_ = sizeof(int16_t);
    return true;
  } else if (type_name == "i4") {
    this->data_type_ = DbgDataType::DT_INT32;
    this->data_type_size_ = sizeof(int32_t);
    return true;
  } else if (type_name == "i8") {
    this->data_type_ = DbgDataType::DT_INT64;
    this->data_type_size_ = sizeof(int64_t);
    return true;
  } else if (type_name == "u1") {
    this->data_type_ = DbgDataType::DT_UINT8;
    this->data_type_size_ = sizeof(uint8_t);
    return true;
  } else if (type_name == "u2") {
    this->data_type_ = DbgDataType::DT_UINT16;
    this->data_type_size_ = sizeof(uint16_t);
    return true;
  } else if (type_name == "u4") {
    this->data_type_ = DbgDataType::DT_UINT32;
    this->data_type_size_ = sizeof(uint32_t);
    return true;
  } else if (type_name == "u8") {
    this->data_type_ = DbgDataType::DT_UINT64;
    this->data_type_size_ = sizeof(uint64_t);
    return true;
  } else if (type_name == "f2") {
    this->data_type_ = DbgDataType::DT_FLOAT16;
    this->data_type_size_ = sizeof(float16);
    return true;
  } else if (type_name == "f4") {
    this->data_type_ = DbgDataType::DT_FLOAT32;
    this->data_type_size_ = kFloat32Size;
    return true;
  } else if (type_name == "f8") {
    this->data_type_ = DbgDataType::DT_FLOAT64;
    this->data_type_size_ = kFloat64Size;
    return true;
  } else if (type_name == "h2") {
    this->data_type_ = DbgDataType::DT_BFLOAT16;
    this->data_type_size_ = sizeof(bfloat16);
    return true;
  } else {
    return false;
  }
}

void TensorData::ConvertStringToDbgType(const std::string &type_name) {
  std::string type_name_lower = type_name;
  std::string trans_true_prefix = "kNumberType";
  if (type_name.find(trans_true_prefix) == 0) {
    type_name_lower = type_name.substr(trans_true_prefix.length());
  }
  (void)std::transform(type_name_lower.begin(), type_name_lower.end(), type_name_lower.begin(), ::tolower);
  if (type_name_lower == "bool") {
    this->data_type_ = DbgDataType::DT_BOOL;
    this->data_type_size_ = sizeof(bool);
  } else if (type_name_lower == "int8") {
    this->data_type_ = DbgDataType::DT_INT8;
    this->data_type_size_ = sizeof(int8_t);
  } else if (type_name_lower == "int16") {
    this->data_type_ = DbgDataType::DT_INT16;
    this->data_type_size_ = sizeof(int16_t);
  } else if (type_name_lower == "int32") {
    this->data_type_ = DbgDataType::DT_INT32;
    this->data_type_size_ = sizeof(int32_t);
  } else if (type_name_lower == "int64") {
    this->data_type_ = DbgDataType::DT_INT64;
    this->data_type_size_ = sizeof(int64_t);
  } else if (type_name_lower == "uint8") {
    this->data_type_ = DbgDataType::DT_UINT8;
    this->data_type_size_ = sizeof(uint8_t);
  } else if (type_name_lower == "uint16") {
    this->data_type_ = DbgDataType::DT_UINT16;
    this->data_type_size_ = sizeof(uint16_t);
  } else if (type_name_lower == "uint32") {
    this->data_type_ = DbgDataType::DT_UINT32;
    this->data_type_size_ = sizeof(uint32_t);
  } else if (type_name_lower == "uint64") {
    this->data_type_ = DbgDataType::DT_UINT64;
    this->data_type_size_ = sizeof(uint64_t);
  } else if (type_name_lower == "float16") {
    this->data_type_ = DbgDataType::DT_FLOAT16;
    this->data_type_size_ = sizeof(float16);
  } else if (type_name_lower == "float32") {
    this->data_type_ = DbgDataType::DT_FLOAT32;
    this->data_type_size_ = kFloat32Size;
  } else if (type_name_lower == "float64") {
    this->data_type_ = DbgDataType::DT_FLOAT64;
    this->data_type_size_ = kFloat64Size;
  } else if (type_name_lower == "") {
    this->data_type_ = DbgDataType::DT_UNDEFINED;
    this->data_type_size_ = 0;
  } else if (type_name_lower == "uint1") {
    this->data_type_ = DbgDataType::DT_UINT1;
    this->data_type_size_ = sizeof(uint8_t) / kUint1NumPerByte;
  } else {
    if (!ConvertNpyStringToDbgType(type_name_lower)) {
      MS_LOG(EXCEPTION) << "Unexpected type name: " << type_name;
    }
  }
}
}  // namespace mindspore
