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

#ifndef MINDSPORE_UNSTACK_H
#define MINDSPORE_UNSTACK_H

#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "cinclude/tensor.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
class OpUnstack : public OpBase {
 public:
  OpUnstack(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
            const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpUnstack() = default;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  int axis_, real_axis, num_;
  int thread_count_;
  DataType data_type_;
  Format run_format_;
  int in_stride, out_count, out_stride, axis_stride;

 protected:
  template <typename T>
  STATUS DoUnstack(void *in, Vector<void *> outs) {
    auto in_ptr = static_cast<T *>(in);
    Vector<T *> out_ptrs;
    for (auto out : outs) {
      out_ptrs.push_back(static_cast<T *>(out));
    }

    for (int ai = 0; ai < num_; ai++) {
      auto out_ptr = out_ptrs[ai];
      for (int oi = 0; oi < out_count; oi++) {
        auto cur_out = out_ptr + oi * in_stride;
        auto cur_in = in_ptr + out_stride * oi + in_stride * ai;
        (void)memcpy(cur_out, cur_in, in_stride * sizeof(T));
      }
    }

    return RET_OK;
  }
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MINDSPORE_UNSTACK_H
