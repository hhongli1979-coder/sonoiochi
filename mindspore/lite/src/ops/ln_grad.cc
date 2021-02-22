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

#include "src/ops/ln_grad.h"
#include <vector>

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int LNGrad::GetBeginParameterAxis() const { return this->primitive_->value.AsLNGrad()->begin_params_axis; }
int LNGrad::GetBeginNormAxis() const { return this->primitive_->value.AsLNGrad()->begin_norm_axis; }

void LNGrad::SetBeginParameterAxis(int begin_params_axis) { this->primitive_->value.AsLNGrad()->begin_params_axis=begin_params_axis; }
void LNGrad::SetBeginNormAxis(int begin_norm_axis) { this->primitive_->value.AsLNGrad()->begin_norm_axis = begin_norm_axis; }
int LNGrad::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_LNGrad;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_LNGrad) {
    MS_LOG(ERROR) << "Primitive type is error :" << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    auto attr = new (std::nothrow) schema::LNGradT();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new primitiveT value failed";
      return RET_ERROR;
    }
    attr->begin_params_axis = -1;
    if (prim.GetAttr("begin_params_axis") != nullptr) {
      attr->begin_params_axis = GetValue<int>(prim.GetAttr("begin_params_axis"));
    }
    attr->begin_norm_axis = -1;
    if (prim.GetAttr("begin_norm_axis") != nullptr) {
      attr->begin_norm_axis = GetValue<int>(prim.GetAttr("begin_norm_axis"));
    }
    this->primitive_->value.value = attr;
  }
  return RET_OK;
}
#else
int LNGrad::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_LNGrad();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_LNGradInput return nullptr";
    return RET_ERROR;
  }
  auto val_offset = schema::CreateLNGrad(*fbb, attr->begin_params_axis(), attr->begin_norm_axis());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_LNGrad, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}

PrimitiveC *LNGradCreator(const schema::Primitive *primitive) { return PrimitiveC::NewPrimitiveC<LNGrad>(primitive); }
Registry LNGradRegistry(schema::PrimitiveType_LNGrad, LNGradCreator);

int LNGrad::GetBeginParameterAxis() const { return this->primitive_->value_as_LNGrad()->begin_params_axis(); }
int LNGrad::GetBeginNormAxis() const { return this->primitive_->value_as_LNGrad()->begin_norm_axis(); }
#endif

int LNGrad::InferShape(std::vector<lite::Tensor *> inputs, std::vector<lite::Tensor *> outputs) {
  if (inputs.size() != 5) {
    MS_LOG(ERROR) << "LNGrad should have five inputs";
    return RET_ERROR;
  }
  if (outputs.size() != 3) {
    MS_LOG(ERROR) << "LNGrad should have three outputs";
    return RET_ERROR;
  }

  auto input_x = inputs.at(0);
  auto input_x_shape = input_x->shape();
  auto output_dx = outputs.at(0);
  auto output_dg = outputs.at(1);
  auto output_db = outputs.at(2);
  MS_ASSERT(input_x != nullptr);
  MS_ASSERT(output_dx != nullptr);
  MS_ASSERT(output_dg != nullptr);
  MS_ASSERT(output_db != nullptr);
  output_dx->set_format(input_x->format());
  output_dg->set_format(input_x->format());
  output_db->set_format(input_x->format());
  output_dx->set_data_type(input_x->data_type());
  output_dg->set_data_type(input_x->data_type());
  output_db->set_data_type(input_x->data_type());
  auto begin_params_axis = GetBeginParameterAxis();
  if (begin_params_axis < 0) {
    begin_params_axis += input_x->shape().size();
  }
  std::vector<int> param_shape;
  for (size_t i = static_cast<size_t>(begin_params_axis); i < input_x_shape.size(); i++) {
    param_shape.push_back(input_x_shape[i]);
  }
  output_dg->set_shape(param_shape);
  output_db->set_shape(param_shape);

  auto begin_norm_axis = GetBeginNormAxis();
  if (begin_norm_axis < 0) {
    begin_norm_axis += input_x_shape.size();
  }
  std::vector<int> norm_shape;
  for (size_t i = static_cast<size_t>(begin_norm_axis); i < input_x->shape().size(); i++) {
    norm_shape.push_back(input_x_shape[i]);
  }
  output_dx->set_shape(norm_shape);
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
