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
#include "src/ops/adam.h"
#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
bool Adam::GetUseNesterov() const { return this->primitive_->value.AsAdam()->useNesterov; }
int Adam::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_Adam;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_Adam) {
    MS_LOG(ERROR) << "Primitive type is error :" << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    auto attr = std::make_unique<schema::AdamT>();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new primitiveT value failed";
      return RET_ERROR;
    }
    attr->useNesterov = GetValue<bool>(prim.GetAttr("use_nesterov"));

    this->primitive_->value.value = attr.release();
    if (this->primitive_->value.value == nullptr) {
      MS_LOG(ERROR) << "new primitiveT value failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
#else
bool Adam::GetUseNesterov() const { return this->primitive_->value_as_Adam()->useNesterov(); }
int Adam::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_Adam();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_Adam return nullptr";
    return RET_ERROR;
  }
  auto val_offset = schema::CreateAdam(*fbb, attr->useNesterov());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_Adam, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}

PrimitiveC *AdamCreator(const schema::Primitive *primitive) { return PrimitiveC::NewPrimitiveC<Adam>(primitive); }
Registry AdamRegistry(schema::PrimitiveType_Adam, AdamCreator);
#endif

int Adam::InferShape(std::vector<lite::Tensor *> inputs, std::vector<lite::Tensor *> outputs) {
  if (10 != inputs.size()) {
    MS_LOG(ERROR) << "Adam should have at 10 input tensors";
    return RET_ERROR;
  }

  if (inputs[0]->ElementsNum() != inputs[1]->ElementsNum() || inputs[0]->ElementsNum() != inputs[2]->ElementsNum() ||
      inputs[0]->ElementsNum() != inputs[9]->ElementsNum() || inputs[3]->ElementsNum() != 1 ||
      inputs[4]->ElementsNum() != 1 || inputs[5]->ElementsNum() != 1 || inputs[6]->ElementsNum() != 1 ||
      inputs[7]->ElementsNum() != 1 || inputs[8]->ElementsNum() != 1) {
    MS_LOG(ERROR) << "error input data size!";
    return RET_ERROR;
  }
  // var
  Tensor *var_tensor = inputs[0];
  std::vector<int32_t> shape0 = var_tensor->shape();
  Tensor *var_out_tensor = outputs[0];
  var_out_tensor->set_data_type(var_tensor->data_type());
  var_out_tensor->SetFormat(var_tensor->GetFormat());
  var_out_tensor->set_shape(shape0);
  // m
  Tensor *m_tensor = inputs[1];
  std::vector<int32_t> shape1 = m_tensor->shape();
  Tensor *m_out_tensor = outputs[1];
  m_out_tensor->set_data_type(m_tensor->data_type());
  m_out_tensor->SetFormat(m_tensor->GetFormat());
  m_out_tensor->set_shape(shape1);
  // v
  Tensor *v_tensor = inputs[0];
  std::vector<int32_t> shape2 = v_tensor->shape();
  Tensor *v_out_tensor = outputs[2];
  v_out_tensor->set_data_type(v_tensor->data_type());
  v_out_tensor->SetFormat(v_tensor->GetFormat());
  v_out_tensor->set_shape(shape2);

  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
