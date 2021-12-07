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

#ifndef OBFUSCATOR_PRIMITIVE_OBFUSCATOR_H
#define OBFUSCATOR_PRIMITIVE_OBFUSCATOR_H

#include "schema/inner/model_generated.h"
#include "include/errorcode.h"

namespace mindspore {
namespace lite {
class PrimitiveObfuscator {
 public:
  PrimitiveObfuscator() = default;
  virtual ~PrimitiveObfuscator(){};
  virtual int TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) = 0;
  virtual int TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) = 0;
};

}  // namespace lite
}  // namespace mindspore
#endif  // OBFUSCATOR_PRIMITIVE_OBFUSCATOR_H
