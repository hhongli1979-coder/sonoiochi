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
#include <vector>
#include "src/ops/tensorlistgetitem.h"

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
TypeId TensorListGetItem::GetElementDType() const {
  return (TypeId)(this->primitive_->value.AsTensorListGetItem()->elementDType);
}

void TensorListGetItem::SetElementDType(int type) {
  this->primitive_->value.AsTensorListGetItem()->elementDType = type;
}

int TensorListGetItem::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_TensorListGetItem;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_TensorListGetItem) {
    MS_LOG(ERROR) << "Primitive type is error :" << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    auto attr = new (std::nothrow) schema::TensorListGetItemT();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new TensorListGetItemT value failed";
      return RET_ERROR;
    }
    if (prim.GetAttr("elementDType") == nullptr) {
      MS_LOG(ERROR) << "TensorListGetItem's attr elementDType is not set";
      return RET_ERROR;
    } else {
      attr->elementDType = CastToInt(prim.GetAttr("elementDType")).front();
    }
    this->primitive_->value.value = attr;
  }
  return RET_OK;
}
#else
TypeId TensorListGetItem::GetElementDType() const {
  return (TypeId)(this->primitive_->value_as_TensorListGetItem()->elementDType());
}

int TensorListGetItem::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_TensorListGetItem();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_TensorListGetItem return nullptr";
    return RET_ERROR;
  }
  auto val_offset = schema::CreateTensorListGetItem(*fbb, attr->elementDType());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_TensorListGetItem, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}

PrimitiveC *TensorListGetItemCreator(const schema::Primitive *primitive) {
  return PrimitiveC::NewPrimitiveC<TensorListGetItem>(primitive);
}
Registry TensorListGetItemRegistry(schema::PrimitiveType_TensorListGetItem, TensorListGetItemCreator);
#endif
bool TensorListGetItem::IsFullyDefined(const std::vector<int> &shape) const {
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] < 0) {
      return false;
    }
  }
  return true;
}

int TensorListGetItem::InferShape(std::vector<lite::Tensor *> inputs_, std::vector<lite::Tensor *> outputs_) {
  auto input0 = reinterpret_cast<TensorList *>(inputs_[0]);
  auto get_index = inputs_[1];
  MS_ASSERT(get_index != nullptr);
  index_ = reinterpret_cast<int *>(get_index->data_c())[0];
  if (index_ < 0 || index_ > static_cast<int>(input0->Size() - 1)) {
    MS_LOG(ERROR) << "index_:" << index_ << "must in [0, " << input0->Size() - 1 << "]";
    return RET_ERROR;
  }
  auto tensor_index = input0->GetDataIndex(index_);
  MS_ASSERT(tensor_index != nullptr);
  auto output = outputs_.front();
  MS_ASSERT(output != nullptr);
  if (input0->data_type() != kTypeUnknown) {
    output->set_data_type(tensor_index->data_type());
    output->set_shape(tensor_index->shape());
  } else {
    element_shape_ = input0->GetElementShape();
    if (!IsFullyDefined(element_shape_)) {
      for (size_t i = 0; i < input0->Size(); ++i) {
        auto input = input0->GetDataIndex(i);
        MS_ASSERT(input != nullptr);
        if (input->data_type() != kTypeUnknown) {
          std::vector<int> tmp = input->shape();
          for (size_t j = 0; j < tmp.size(); ++j) {
            element_shape_[j] = element_shape_[j] >= 0 ? element_shape_[j] : tmp[j];
          }
        }
      }
      if (!IsFullyDefined(element_shape_)) {
        MS_LOG(ERROR) << "element_shape_ Is Not FullyDefined!";
        return RET_ERROR;
      }
    }
    output->set_data_type(GetElementDType());
    output->set_shape(element_shape_);
  }
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
