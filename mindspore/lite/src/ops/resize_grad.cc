/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "src/ops/resize_grad.h"

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int ResizeGrad::GetMethod() const { return this->primitive_->value.AsResizeGrad()->method; }
bool ResizeGrad::GetAlignCorners() const { return this->primitive_->value.AsResizeGrad()->alignCorners; }
void ResizeGrad::SetMethod(int method) {
  this->primitive_->value.AsResizeGrad()->method = (schema::ResizeMethod)method;
}
void ResizeGrad::SetAlignCorners(bool align_corners) {
  this->primitive_->value.AsResizeGrad()->alignCorners = align_corners;
}

int ResizeGrad::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_ResizeGrad;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_ResizeGrad) {
    MS_LOG(ERROR) << "primitive_ type is error:" << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    auto attr = new (std::nothrow) schema::ResizeGradT();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new attr value failed";
      return RET_ERROR;
    }
    if (prim.instance_name() == "ResizeNearestNeighborGrad") {
      attr->method = schema::ResizeMethod_NEAREST;
    } else if (prim.instance_name() == "ResizeBilinearGrad") {
      attr->method = schema::ResizeMethod_LINEAR;
    } else {
      delete attr;
      MS_LOG(ERROR) << "wrong resize type";
      return RET_ERROR;
    }
    attr->alignCorners = GetValue<bool>(prim.GetAttr("align_corners"));
    this->primitive_->value.value = attr;
    if (this->primitive_->value.value == nullptr) {
      if (attr != nullptr) {
        delete attr;
      }
      MS_LOG(ERROR) << "new primitiveT value failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
#else
int ResizeGrad::GetMethod() const { return this->primitive_->value_as_ResizeGrad()->method(); }
bool ResizeGrad::GetAlignCorners() const { return this->primitive_->value_as_ResizeGrad()->alignCorners(); }

int ResizeGrad::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_ResizeGrad();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_ResizeGrad return nullptr";
    return RET_ERROR;
  }
  auto val_offset =
    schema::CreateResizeGrad(*fbb, attr->method(), attr->alignCorners());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_ResizeGrad, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}

PrimitiveC *ResizeGradCreator(const schema::Primitive *primitive) {
  return PrimitiveC::NewPrimitiveC<ResizeGrad>(primitive);
}
Registry ResizeGradRegistry(schema::PrimitiveType_ResizeGrad, ResizeGradCreator);
#endif

int64_t ResizeGrad::new_height() const { return new_height_; }
int64_t ResizeGrad::new_width() const { return new_width_; }

int ResizeGrad::InferShape(std::vector<lite::Tensor *> inputs_, std::vector<lite::Tensor *> outputs_) {
  MS_ASSERT(this->primitive_ != nullptr);
  if (inputs_.size() != kDoubleNum) {
    MS_LOG(INFO) << "Invalid input numbers" << inputs_.size();
    return RET_INFER_INVALID;
  }
  auto input = inputs_.front();
  if (input == nullptr) {
    return RET_ERROR;
  }
  if (!input->shape().empty() && input->shape().size() != 4) {
    MS_LOG(ERROR) << "Size of input shape is wrong.";
    return RET_ERROR;
  }

  auto output = outputs_.front();
  if (output == nullptr) {
    return RET_NULL_PTR;
  }
  output->set_data_type(input->data_type());
  output->set_format(input->format());
  if (!infer_flag()) {
    return RET_INFER_INVALID;
  }

  std::vector<int> output_shape;
  output_shape.push_back(input->Batch());
  auto ret = RET_OK;
  if (GetMethod() == schema::ResizeMethod_NEAREST) {
    ret = CalculateNewHeightAndWidth(inputs_);
  } else {
    if (inputs_.at(1)->format() == inputs_.at(0)->format()) {
      new_height_ = inputs_.at(1)->Height();
      new_width_ = inputs_.at(1)->Width();
    } else {
      ret = RET_ERROR;
    }
  }
  if (ret == RET_OK) {
    output_shape.push_back(new_height_);
    output_shape.push_back(new_width_);
    output_shape.push_back(input->Channel());
    output->set_shape(output_shape);
  }
  return ret;
}

int ResizeGrad::CalculateNewHeightAndWidth(const std::vector<lite::Tensor *> &inputs) {
  if (inputs.size() != kDoubleNum) {
    MS_LOG(INFO) << "Invalid input numbers" << inputs.size();
    return RET_INFER_INVALID;
  }
  auto shape_tensor = inputs.at(1);
  if (shape_tensor->data_c() == nullptr) {
    MS_LOG(INFO) << "Invalid shape tensor";
    return RET_INFER_INVALID;
  }
  size_t shape_size = shape_tensor->ElementsNum();
  if (shape_size != kDoubleNum) {
    MS_LOG(INFO) << "Invalid shape tensor size";
    return RET_INFER_INVALID;
  }
  auto data = reinterpret_cast<int32_t *>(shape_tensor->data_c());
  if (data == nullptr) {
    MS_LOG(INFO) << "Resize Grad op size can't cast float.";
    return RET_INFER_INVALID;
  }
  new_height_ = data[0];
  new_width_ = data[1];
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
