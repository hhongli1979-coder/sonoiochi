/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include <vector>
#include <set>
#include <cmath>
#include "ir/dtype/type_id.h"
#include "mindspore/lite/c_ops/primitive_c.h"
#ifdef PRIMITIVE_WRITEABLE
#include "schema/inner/model_generated.h"
#else
#include "schema/model_generated.h"
#endif

#ifndef LITE_MINDSPORE_LITE_C_OPS_DEPTHWISE_CONV2D_H_
#define LITE_MINDSPORE_LITE_C_OPS_DEPTHWISE_CONV2D_H_

namespace mindspore{
class DepthwiseConv2D : public PrimitiveC {
 public:
  explicit DepthwiseConv2D(schema::Primitive *primitive) : PrimitiveC(primitive) {}
  const schema::DepthwiseConv2D *GetAttribute() const { return this->primitive->value_as_DepthwiseConv2D(); }
  int InferShape(std::vector<lite::tensor::Tensor *> inputs_, std::vector<lite::tensor::Tensor *> outputs_) override;
  int PadUp() const;
  int PadDown() const;
  int PadLeft() const;
  int PadRight() const;

  int GetKernelW() const;
  int GetKernelH() const;
  int GetStrideW() const;
  int GetStrideH() const;
  int GetPadRight() const;
  int GetPadLeft() const;
  int GetPadDown() const;
  int GetPadUp() const;
  int GetDilateH() const;
  int GetDilateW() const;
  int GetChannelIn() const;
  int GetChannelMultiplier() const;
  bool GetHasBias() const;
  int GetPadMode() const;
  int GetActivationType() const;
  int GetFormat() const;

  void SetKernelW(int kernel_w);
  void SetKernelH(int kernel_h);
  void SetStrideW(int stride_w);
  void SetStrideH(int stride_j);
  void SetPadRight(int pad_right);
  void SetPadLeft(int pad_left);
  void SetPadDown(int pad_down);
  void SetPadUp(int pad_up);
  void SetDilateH(int dilate_h);
  void SetDilateW(int dilate_w);
  void SetChannelIn(int chanel_in);
  void SetChannelMultiplier(int channel_multiplier);
  void SetHasBias(bool has_bias);
  void SetPadMode(int pad_mode);
  void SetActivationType(int activation_type);
  void SetFormat(int format);


 protected:
  int pad_u_ = 0;
  int pad_d_ = 0;
  int pad_l_ = 0;
  int pad_r_ = 0;
};
}

#endif  // LITE_MINDSPORE_LITE_C_OPS_DEPTHWISE_CONV2D_H_
