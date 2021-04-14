/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef LITE_MINDSPORE_LITE_TOOLS_CONVERTER_OPS_CUSTOM_H_
#define LITE_MINDSPORE_LITE_TOOLS_CONVERTER_OPS_CUSTOM_H_
#include <string>
#include <utility>
#include <vector>
#include <memory>
#include <unordered_map>
#include "ops/primitive_c.h"
#include "schema/inner/model_generated.h"
#include "ir/anf.h"

namespace mindspore {
namespace lite {
class Attribute : public Value {
 public:
  explicit Attribute(std::string name, std::vector<uint8_t> data)
      : Value(kString), name_(std::move(name)), data_(std::move(data)) {}
  explicit Attribute(const ValuePtr &v) {}
  ~Attribute() override = default;
  MS_DECLARE_PARENT(Attribute, Value)

  const std::string &name() const { return name_; }
  const std::vector<uint8_t> &data() const { return data_; }

  bool operator==(const Value &other) const override {
    if (other.isa<Attribute>()) {
      auto other_ = dynamic_cast<const Attribute &>(other);
      return *this == other_;
    } else {
      return false;
    }
  }
  bool operator==(const Attribute &other) const { return name_ == other.name_; }

 private:
  std::string name_;
  std::vector<uint8_t> data_;
};
using AttributePtr = std::shared_ptr<Attribute>;
AttributePtr MakeAttributeVec(const std::vector<schema::AttributeT> &attrs);
std::vector<std::unique_ptr<schema::AttributeT>> GetAttributeVec(const AttributePtr &vec);

constexpr auto kNameCustom = "Custom";
constexpr auto kType = "type";
constexpr auto kAttr = "attr";

class Custom : public ops::PrimitiveC {
 public:
  Custom() : PrimitiveC(kNameCustom) {}
  ~Custom() override = default;
  MS_DECLARE_PARENT(Custom, PrimitiveC);
  void Init(const std::string &type, const std::vector<schema::AttributeT> &attrs);
  void set_type(const std::string &type);
  std::string get_type() const;
  void set_attr(const std::vector<schema::AttributeT> &attrs);
  std::vector<std::unique_ptr<schema::AttributeT>> get_attr() const;
};

}  // namespace lite
}  // namespace mindspore

#endif  // LITE_MINDSPORE_LITE_TOOLS_CONVERTER_OPS_CUSTOM_H_
