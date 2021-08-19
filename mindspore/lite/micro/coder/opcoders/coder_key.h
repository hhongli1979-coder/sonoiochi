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

#ifndef MINDSPORE_LITE_MICRO_CODER_OPCODERS_CODER_KEY_H_
#define MINDSPORE_LITE_MICRO_CODER_OPCODERS_CODER_KEY_H_

#include <string>
#include "ir/dtype/type_id.h"
#include "schema/ops_generated.h"
#include "include/model.h"
#include "coder/config.h"
#include "coder/utils/type_cast.h"

namespace mindspore::lite::micro {
class CoderKey {
 public:
  CoderKey() = delete;

  CoderKey(Target target, TypeId data_type, int op_type) : target_(target), data_type_(data_type), op_type_(op_type) {}

  CoderKey AllKey() const {
    CoderKey key(kAllTargets, data_type_, op_type_);
    return key;
  }

  bool operator<(CoderKey rhs) const {
    return std::tie(this->target_, this->data_type_, this->op_type_) <
           std::tie(rhs.target_, rhs.data_type_, rhs.op_type_);
  }

  std::string ToString() const {
    std::ostringstream code;
    code << "target: " << EnumNameTarget(target_) << "\t"
         << "data_type_: " << data_type_ << "\t"
         << "op_type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(op_type_));
    return code.str();
  }

  ~CoderKey() = default;

 private:
  Target target_ = kTargetUnknown;
  TypeId data_type_ = kTypeUnknown;
  int op_type_ = schema::PrimitiveType_NONE;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_MICRO_CODER_OPCODERS_OP_CODER_REGISTER_H_
