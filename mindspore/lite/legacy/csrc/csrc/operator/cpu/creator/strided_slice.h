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

#ifndef MS_OP_STRIDED_SLICE_H
#define MS_OP_STRIDED_SLICE_H

#include "base_slice.h"

namespace mindspore {
namespace predict_c {
#define kStridedSliceInputNum 1
#define kStridedSliceOutputNum 1
// todo(00500767) support begin is bigger than end
class OpStridedSlice : public OpBaseSlice {
 public:
  OpStridedSlice(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc);

  ~OpStridedSlice() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

 protected:
  void ApplyNewAxisMask();
  void ApplyBeginMask();
  void ApplyEndMask();
  void ApplyEllipsisMask();
  void ApplyShrinkAxisMask();
  // infer shape
  Vector<bool> newAxisMask;
  Vector<bool> beginMask;
  Vector<bool> endMask;
  Vector<bool> ellipsisMask;
  Vector<bool> shrinkAxisMask;
  size_t oriInDimNum;
  Vector<int64_t> inShape;
  Vector<int64_t> outShape;
  Vector<int64_t> outShapeBeforeShrink;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_STRIDED_SLICE_H
