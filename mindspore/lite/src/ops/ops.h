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

#ifndef LITE_OPS_H
#define LITE_OPS_H

#include "schema/anf_ir_generated.h"
#include "src/ir/tensor.h"

namespace mindspore::lite {
class Primitive {
 public:
  explicit Primitive(schema::Primitive *primitive) : primitive(primitive){};
  const schema::Primitive *Value() const { return this->primitive; }
  schema::PrimitiveType Type() const { return this->primitive->value_type(); }
  const void *Attribute() const { return this->primitive->value(); }
  virtual int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const = 0;

 protected:
  schema::Primitive *primitive;
};

class Conv2D : public Primitive {
 public:
  explicit Conv2D(schema::Primitive *primitive) : Primitive(primitive){};

  const schema::Conv2D *Conv2DAttribute() const { return this->primitive->value_as_Conv2D(); }

  // todo hangangqiang
  void ConvInferShape(int input_h, int input_w, int *output_h, int *output_w) const {
    MS_EXCEPTION_IF_NULL(this->primitive);
    auto conv2DPrim = this->primitive->value_as_Conv2D();
//    int kernel_w = param->kernel_w_;
//    int kernel_h = param->kernel_h_;
//    int stride_w = param->stride_w_;
//    int stride_h = param->stride_h_;
//    int dilate_w = param->dilation_w_;
//    int dilate_h = param->dilation_h_;
//    int pad_w = param->pad_w_;
//    int pad_h = param->pad_h_;
//
//    if (std::string(param->pad_mode_) == "pad_same") {
//      *output_w = ceil((float)input_w / (float)stride_w);
//      *output_h = ceil((float)(float)input_h / (float)stride_h);
//      param->pad_w_ = ((*output_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - input_w) / 2;
//      param->pad_h_ = ((*output_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - input_h) / 2;
//    } else {
//      *output_w = ceil(((float)input_w + pad_w + pad_w - ((float)kernel_w - 1) * (float)dilate_w) / (float)stride_w);
//      *output_h = ceil(((float)input_h + pad_h + pad_h - ((float)kernel_h - 1) * (float)dilate_h) / (float)stride_h);
//    }
    *output_w = 28;
    *output_h = 28;
  }

  int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const override {
    if (2 != inputs_.size() && 3 != inputs_.size()) {
      MS_LOG(ERROR) << "Add should has two or three inputs";
      return -1;
    }
    if (1 != outputs_.size()) {
      MS_LOG(ERROR) << "Add should has one outputs";
      return -1;
    }
    auto *input_tensor = inputs_.front();
    auto *weight_tensor = inputs_.at(1);
    auto *out_tensor = outputs_.front();
    MS_ASSERT(input_tensor != nullptr);
    MS_ASSERT(out_tensor != nullptr);

    auto in_shape = input_tensor->shape();
    int input_h = in_shape.at(1);
    int input_w = in_shape.at(2);
    int output_w = 0, output_h = 0;

    this->ConvInferShape(input_h, input_w, &output_h, &output_w);

    std::vector<int> out_shape{input_tensor->shape()};
    out_shape.at(1) = output_h;
    out_shape.at(2) = output_w;
    out_shape.at(3) = weight_tensor->shape()[0];
    out_tensor->set_shape(out_shape);
    out_tensor->set_data_type(input_tensor->data_type());
    return 0;
  };
};
}  // namespace mindspore::lite

#endif  // LITE_OPS_H
