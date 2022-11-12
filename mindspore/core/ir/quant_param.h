/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_IR_QUANT_PARAM_H
#define MINDSPORE_CORE_IR_QUANT_PARAM_H

#include "utils/hash_map.h"
#include "ir/primal_attr.h"

namespace mindspore {

/// \brief QuantParam defines tensor quantization param of MindSpore.
class QuantParamPrimitive {
public:
  ~QuantParamPrimitive() = default;

  /// \brief Add attribute to QuantParam attribute map.
  ///
  /// \param[in] name The name of attribute.
  /// \param[in] attr The value of attribute.
  /// \return The QuantParam to which attribute has been added.
  QuantParamPrimitive &AddAttr(const std::string &name, const ValuePtr &attr) {
    attrs_[name] = attr;
    return *this;
  }

  /// \brief Delete the attribute.
  ///
  /// \param[in] name The name of attribute to be delete.
  /// \return The QuantParam to which attribute has been added.
  QuantParamPrimitive &DelAttr(const std::string &name) {
    (void)attrs_.erase(name);
    return *this;
  }
  /// \brief Use add attribute by using a map,all elements of the map will be added in the QuantParam's attribute map.
  ///
  /// \param[in] attrs The attribute map needs to be added in the QuantParam attribute.
  /// \return The QuantParam to which attribute has been added.
  QuantParamPrimitive &SetAttrs(const mindspore::HashMap<std::string, ValuePtr> &attrs) {
    for (auto &attr : attrs) {
      attrs_[attr.first] = attr.second;
    }
    return *this;
  }
  /// \brief Set attribute to the quant param attribute map.
  void set_attr(const std::string &attrName, const ValuePtr &attr) { attrs_[attrName] = attr; }
  /// \brief Get QuantParam's attribute.
  ///
  /// \param[in] attrName QuantParam attribute name.
  /// \return The value of attribute in QuantParam attribute map, if the map is not
  ValuePtr GetAttr(const std::string &attrName) const {
    auto iter = attrs_.find(attrName);
    return iter == attrs_.cend() ? nullptr : iter->second;
  }
  /// \brief Get QuantParam's all attributes.
  ///
  /// \return The QuantParam's all attribute.
  const mindspore::HashMap<std::string, ValuePtr> &attrs() const { return attrs_; }

private:
  std::string quant_algo_name_;
  mindspore::HashMap<std::string, ValuePtr> attrs_;
};
}  // namespace mindspore
#endif  // MINDSPORE_CORE_IR_QUANT_PARAM_H
