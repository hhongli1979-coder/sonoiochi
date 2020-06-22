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
#ifndef MINDSPORE_RESIZE_WITH_BBOX_OP_H
#define MINDSPORE_RESIZE_WITH_BBOX_OP_H


#include <memory>
#include <vector>

#include "dataset/core/tensor.h"
#include "dataset/kernels/image/image_utils.h"
#include "dataset/kernels/tensor_op.h"
#include "dataset/util/status.h"
#include "dataset/kernels/image/resize_op.h"

namespace mindspore {
namespace dataset {
class ResizeWithBBoxOp : public ResizeOp {
 public:

  // Resize the input image to the given size and adjust the annotations accordingly

  explicit ResizeWithBBoxOp(int32_t size_1, int32_t size_2 = kDefWidth, InterpolationMode mInterpolation = kDefInterpolation)
    : ResizeOp(size_1, size_2, mInterpolation )  {}

  ~ResizeWithBBoxOp() override = default;

  void Print(std::ostream &out) const override { out << "ResizeWithBBoxOp: " << size1_ << " " << size2_; }

  Status Compute(const std::vector<std::shared_ptr<Tensor>> &input, std::vector<std::shared_ptr<Tensor>> *output) override;

};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_RESIZE_WITH_BBOX_OP_H
