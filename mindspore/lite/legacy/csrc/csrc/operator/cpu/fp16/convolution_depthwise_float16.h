/*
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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP16_CONVOLUTION_DEPTHWISE_FLOAT16_H_
#define PREDICT_SRC_OPERATOR_CPU_FP16_CONVOLUTION_DEPTHWISE_FLOAT16_H_


#include "cinclude/ms_collection.h"
#include <algorithm>
#ifndef FP16_DEBUG
#include "arm_neon.h"
#endif
#include "csrc/op.h"
#include "cinclude/errorcode.h"
#include "cinclude/tensor.h"
#include "csrc/op_common.h"
#include "csrc/op_registry.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/creator/convolution_depthwise.h"

namespace mindspore {
namespace predict_c {
#ifndef FP16_DEBUG
#define SIZE_OF_DATA sizeof(float16_t)
#else
#define SIZE_OF_DATA sizeof(float)
#endif

class ConvDwFp16 : public OpConvDw {
 public:
  ConvDwFp16(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
             const InnerContext *ctx, const OpDesc &desc);
  ~ConvDwFp16();
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int DoExecute(int task_id);

 private:
  int InitParam(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int InitWeight(const Vector<Tensor *> &inputs);
  int InitBias(const Vector<Tensor *> &inputs);

#ifndef FP16_DEBUG
  void ComputeBorder(float16_t *dst_ptr, const float16_t *src_ptr, const float16_t *weight_ptr,
                     const float16_t *bias_ptr, int cur_left, int cur_top, int cur_right, int cur_botton);
#else
  void ComputeBorder(float *dst_ptr, const float *src_ptr, const float *weight_ptr, const float *bias_ptr, int cur_left,
                     int cur_top, int cur_right, int cur_botton);
#endif

  int thread_count_;
  FmkType fmk_;

#ifndef FP16_DEBUG
  float16_t *bias_ptr_, *weight_ptr_;
  float16_t *input_ptr_, *output_ptr_;
#else
  float *bias_ptr_, *weight_ptr_;
  float *input_ptr_, *output_ptr_;
#endif

  size_t top_, left_, bottom_, right_;
  size_t kernel_size_, weight_c4_size_;
  size_t in_h_c4_step_, in_c_c4_step_;
  size_t out_h_c4_step_, out_c_c4_step_;
  size_t dialate_w_c4_step_, dialate_h_c4_step_;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_FP16_CONVOLUTION_DEPTHWISE_FLOAT16_H_
