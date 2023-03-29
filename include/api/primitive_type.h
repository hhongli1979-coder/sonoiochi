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

#ifndef MINDSPORE_LITE_INCLUDE_PRIMITIVE_TYPE_H
#define MINDSPORE_LITE_INCLUDE_PRIMITIVE_TYPE_H

#if defined FLATBUFFERS_PRIMITIVE_ONLY

#include "schema/model_generated.h"

namespace mindspore::lite {
using PrimitiveType = schema::PrimitiveType;
}
#elif defined PROTOCOLBUFFERS_PRIMITIVE_ONLY

#include <string>

namespace mindspore::lite {
using PrimitiveType = std::string;
}
#else

#include <string>
#include <ostream>

#include "schema/model_generated.h"

namespace mindspore::lite {
enum PrimitiveMetaType { kProtocolbuffersPrimitive = 0, kFlatbuffersPrimitive, kNonePrimitive };

class PrimitiveType {
 public:
  PrimitiveType()
      : protocolbuffers_type_(""), meta_type_(kNonePrimitive), flatbuffers_type_(schema::PrimitiveType_NONE) {}

  explicit PrimitiveType(const std::string &primitive_type)
      : protocolbuffers_type_(primitive_type),
        meta_type_(kProtocolbuffersPrimitive),
        flatbuffers_type_(schema::PrimitiveType_NONE) {}

  explicit PrimitiveType(schema::PrimitiveType primitive_type)
      : protocolbuffers_type_(""), meta_type_(kFlatbuffersPrimitive), flatbuffers_type_(primitive_type) {}

  explicit PrimitiveType(const char primitive_type[])
      : protocolbuffers_type_(primitive_type),
        meta_type_(kProtocolbuffersPrimitive),
        flatbuffers_type_(schema::PrimitiveType_NONE) {}

  virtual ~PrimitiveType() = default;

  bool operator==(const std::string &other) {
    if (meta_type_ == kProtocolbuffersPrimitive) {
      return protocolbuffers_type_ == other;
    }
    return false;
  }

  bool operator==(schema::PrimitiveType other) {
    if (meta_type_ == kFlatbuffersPrimitive) {
      return flatbuffers_type_ == other;
    }
    return false;
  }

  PrimitiveType &operator=(const std::string &other) {
    this->meta_type_ = kProtocolbuffersPrimitive;
    this->protocolbuffers_type_ = other;
    this->flatbuffers_type_ = schema::PrimitiveType_NONE;
    return *this;
  }

  PrimitiveType &operator=(const schema::PrimitiveType &other) {
    this->meta_type_ = kFlatbuffersPrimitive;
    this->protocolbuffers_type_ = "";
    this->flatbuffers_type_ = other;
    return *this;
  }

  friend std::ostream &operator<<(std::ostream &out, PrimitiveType &type) {
    out << type.ToString();
    return out;
  }

  std::string ToString() {
    if (this->meta_type_ == kFlatbuffersPrimitive) {
      return std::to_string(static_cast<int>(this->flatbuffers_type_));
    }
    if (this->meta_type_ == kProtocolbuffersPrimitive) {
      return this->protocolbuffers_type_;
    }
    return "";
  }

 private:
  PrimitiveMetaType meta_type_;
  std::string protocolbuffers_type_;        // pritmitive_type used by FunctionGraph
  schema::PrimitiveType flatbuffers_type_;  // primitive_type used by LiteGraph
};
#endif
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_INCLUDE_PRIMITIVE_TYPE_H
