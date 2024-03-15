/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_UTILS_SIMPLE_INFO_H_
#define MINDSPORE_CORE_UTILS_SIMPLE_INFO_H_

#include <memory>
#include "mindapi/base/macros.h"
#include "mindapi/base/shape_vector.h"
#include "ir/dtype/type.h"

namespace mindspore {
// Save the shape and dtype info of op inputs or outputs, where size is the size of the inputs or outputs element, and
// equal to the size of shape_vector_ and dtype_vector_
struct ValueSimpleInfo {
  size_t size;
  ShapeArray shape_vector_;
  TypePtrList dtype_vector_;
};
using ValueSimpleInfoPtr = std::shared_ptr<ValueSimpleInfo>;
}  // namespace mindspore
#endif
