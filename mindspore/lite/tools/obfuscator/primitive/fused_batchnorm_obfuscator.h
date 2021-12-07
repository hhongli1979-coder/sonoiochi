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

#ifndef LITE_FUSED_BATCHNORM_OBFUSCATOR_H
#define LITE_FUSED_BATCHNORM_OBFUSCATOR_H

#include "src/common/file_utils.h"
#include "tools/obfuscator/primitive/primitive_obfuscator.h"

#include <memory>

namespace mindspore {
namespace lite {
class FusedBatchNormObfuscator : public PrimitiveObfuscator {
 public:
  FusedBatchNormObfuscator() = default;
  ~FusedBatchNormObfuscator() = default;
  int TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) override;
  int TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) override;
};

}  // namespace lite
}  // namespace mindspore
#endif  // LITE_FUSED_BATCHNORM_OBFUSCATOR_H
