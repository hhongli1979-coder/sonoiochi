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

#ifndef PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_FLOAT16_H_
#define PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_FLOAT16_H_


#include "cinclude/ms_collection.h"
#include <algorithm>
#include "arm_neon.h"
#include "cinclude/errorcode.h"
#include "cinclude/tensor.h"
#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/op_registry.h"
#include "csrc/operator/cpu/common/convolution_base.h"

namespace mindspore {
namespace predict_c {
#define OUTPUT_PIX_TILE_SIZE 8
#define OUTPUT_CHN_TILE_SIZE 8

class DeconvolutionFloat16 : public ConvBase {
 public:
  DeconvolutionFloat16(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc);
  ~DeconvolutionFloat16();
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int DoExecute(int task_id);

 private:
  int InitDataPtr(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int InitWeightData(const Vector<Tensor *> &inputs);
  int InitBiasData(const Vector<Tensor *> &inputs);
  int InitParam(const Vector<Tensor *> &inputs);

  int CreateZeroTensor(Tensor *input);
  void DoPreTrans();
  void computeConv(const float16_t *in, float16_t *out, size_t outputPixStart, size_t outputChnStart,
                   size_t outputPixSize, size_t outputChnSize);

  float16_t **indirect_buffer_;
  float16_t *fp16_bias_ptr_;
  float16_t *fp16_weight_ptr_;
  float16_t *fp16_input_ptr_;
  float16_t *fp16_output_ptr_;
  float16_t *fp16_zero_ptr_;
  float16_t *fp16_zero_pointer_;

  size_t kernel_size_, output_size_, output_tiled_size_, output_c8_;
  int relu_mode_;
  int thread_count_;
  FmkType fmk;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_FLOAT16_H_
