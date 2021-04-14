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

#include "tools/converter/ops/custom.h"
#include <memory>
#include "schema/inner/model_generated.h"

namespace mindspore {
namespace lite {
namespace {
void SplitStr(const std::string &str, std::vector<std::string> *tokens, const char delim = ' ') {
  tokens->clear();
  std::istringstream iss(str);
  std::string tmp;
  while (std::getline(iss, tmp, delim)) {
    if (!tmp.empty()) {
      tokens->emplace_back(std::move(tmp));
    }
  }
}
}  // namespace

AttributePtr MakeAttributeVec(const std::vector<schema::AttributeT> &attrs) {
  std::string names;
  std::string datas_str;
  for (auto &attr : attrs) {
    names.append(attr.name + "\n");
    std::string v(attr.data.begin(), attr.data.end());
    datas_str.append(v + "\n");
  }
  datas_str.pop_back();
  names = names.substr(0, names.size() - 1);
  std::vector<uint8_t> data(datas_str.begin(), datas_str.end());
  return std::make_shared<Attribute>(names, data);
}

std::vector<std::unique_ptr<schema::AttributeT>> GetAttributeVec(const ValuePtr &vec) {
  auto attribute = vec->cast<AttributePtr>();
  if (vec == nullptr) {
    MS_LOG(EXCEPTION) << "Attribute is nullptr";
  }
  std::vector<std::string> names_vec;
  SplitStr(attribute->name(), &names_vec, '\n');
  std::string data(attribute->data().begin(), attribute->data().end());
  std::vector<std::string> datas_vec;
  SplitStr(data, &datas_vec, '\n');

  std::vector<std::unique_ptr<schema::AttributeT>> rets;
  for (size_t i = 0; i < names_vec.size(); i++) {
    std::unique_ptr<schema::AttributeT> attr(new schema::AttributeT());
    attr->name = names_vec[i];
    attr->data.assign(datas_vec[i].begin(), datas_vec[i].end());
    rets.push_back(std::move(attr));
  }
  return rets;
}

void Custom::Init(const std::string &type, const std::vector<schema::AttributeT> &attrs) {
  this->set_type(type);
  this->set_attr(attrs);
}

void Custom::set_type(const std::string &type) { this->AddAttr(kType, MakeValue(type)); }

std::string Custom::get_type() const {
  auto value_ptr = this->GetAttr(kType);
  return GetValue<std::string>(value_ptr);
}

void Custom::set_attr(const std::vector<schema::AttributeT> &attrs) {
  auto val = MakeAttributeVec(attrs);
  this->AddAttr(kAttr, val);
}

std::vector<std::unique_ptr<schema::AttributeT>> Custom::get_attr() const {
  auto value_ptr = this->GetAttr(kAttr);
  return GetAttributeVec(value_ptr);
}
}  // namespace lite
}  // namespace mindspore
