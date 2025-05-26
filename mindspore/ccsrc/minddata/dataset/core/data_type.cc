/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/core/data_type.h"
#include "minddata/dataset/util/log_adapter.h"

namespace mindspore {
namespace dataset {
uint8_t DataType::SizeInBytes() const {
  if (type_ < DataType::NUM_OF_TYPES) {
    return kTypeInfo[type_].sizeInBytes_;
  } else {
    return 0;
  }
}

DataType::DataType(const std::string &type_str) {
  if (type_str == "bool") {
    type_ = DE_BOOL;
  } else if (type_str == "int8") {
    type_ = DE_INT8;
  } else if (type_str == "uint8") {
    type_ = DE_UINT8;
  } else if (type_str == "int16") {
    type_ = DE_INT16;
  } else if (type_str == "uint16") {
    type_ = DE_UINT16;
  } else if (type_str == "int32") {
    type_ = DE_INT32;
  } else if (type_str == "uint32") {
    type_ = DE_UINT32;
  } else if (type_str == "int64") {
    type_ = DE_INT64;
  } else if (type_str == "uint64") {
    type_ = DE_UINT64;
  } else if (type_str == "float16") {
    type_ = DE_FLOAT16;
  } else if (type_str == "float32") {
    type_ = DE_FLOAT32;
  } else if (type_str == "float64") {
    type_ = DE_FLOAT64;
  } else if (type_str == "string") {
    type_ = DE_STRING;
  } else if (type_str == "bytes") {
    type_ = DE_BYTES;
  } else {
    type_ = DE_UNKNOWN;
  }
}

std::string DataType::ToString() const {
  if (type_ < DataType::NUM_OF_TYPES) {
    return kTypeInfo[type_].name_;
  } else {
    return "unknown";
  }
}
}  // namespace dataset
}  // namespace mindspore
