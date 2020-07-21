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
#define kSliceInputNum 1
#define kSliceOutputNum 1
#define kSliceInputIndex0 0
#define kSliceOutputIndex 0

class OpSlice : public OpBaseSlice {
 public:
  OpSlice(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
          const InnerContext *ctx, const OpDesc &desc);
  ~OpSlice() override = default;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

 protected:
  int CalcDim(int sliceIndex, int dim);
  STATUS SetOutputSliceData(void *data, int64_t data_size, DataType data_type, Vector<int64_t> &input_dims,
                            Vector<int64_t> &output_dims, Tensor *output);
  Vector<int32_t> sizes;
  FmkType fmk_type_;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_STRIDED_SLICE_H
