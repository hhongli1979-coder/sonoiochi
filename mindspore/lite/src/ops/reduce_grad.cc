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

#include "src/ops/reduce_grad.h"
#include <memory>

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
std::vector<int> ReduceGrad::GetAxes() const { return this->primitive_->value.AsReduceGrad()->axes; }
int ReduceGrad::GetKeepDims() const { return this->primitive_->value.AsReduceGrad()->keepDims; }
int ReduceGrad::GetMode() const { return this->primitive_->value.AsReduceGrad()->mode; }
bool ReduceGrad::GetReduceGradToEnd() const { return this->primitive_->value.AsReduceGrad()->reduceToEnd; }

void ReduceGrad::SetAxes(const std::vector<int> &axes) { this->primitive_->value.AsReduceGrad()->axes = axes; }
void ReduceGrad::SetKeepDims(int keep_dims) { this->primitive_->value.AsReduceGrad()->keepDims = keep_dims; }
void ReduceGrad::SetMode(int mode) { this->primitive_->value.AsReduceGrad()->mode = (schema::ReduceMode)mode; }
void ReduceGrad::SetReduceToEnd(bool reduce_to_end) {
  this->primitive_->value.AsReduceGrad()->reduceToEnd = reduce_to_end;
}

int ReduceGrad::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_ReduceGrad;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_ReduceGrad) {
    MS_LOG(ERROR) << "Primitive type is error :" << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    auto attr = new (std::nothrow) schema::ReduceGradT();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new primitiveT value failed";
      return RET_ERROR;
    }
    attr->mode = schema::ReduceMode_ReduceSum;

    attr->keepDims = GetValue<bool>(prim.GetAttr("keep_dims"));
    if (inputs.size() == kAnfPopulaterTwo) {
      auto inputNode = inputs[kAnfPopulaterOne];
      MS_ASSERT(inputNode != nullptr);
      if (inputNode->isa<ValueNode>()) {
        auto valueNode = inputNode->cast<ValueNodePtr>();
        MS_ASSERT(valueNode != nullptr);
        auto value = valueNode->value();
        MS_ASSERT(value != nullptr);
        if (value->isa<ValueTuple>()) {
          auto valTuplPtr = dyn_cast<ValueTuple>(value);
          MS_ASSERT(valTuplPtr != nullptr);
          for (size_t i = 0; i < valTuplPtr->size(); i++) {
            auto elem = dyn_cast<Int32Imm>((*valTuplPtr)[i]);
            MS_ASSERT(elem != nullptr);
            attr->axes.emplace_back(elem->value());
          }
        }
      }
    }
    this->primitive_->value.value = attr;
    if (this->primitive_->value.value == nullptr) {
      MS_LOG(ERROR) << "primitive value is nullptr";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

#else

std::vector<int> ReduceGrad::GetAxes() const {
  auto fb_vector = this->primitive_->value_as_ReduceGrad()->axes();
  return std::vector<int>(fb_vector->begin(), fb_vector->end());
}
int ReduceGrad::GetKeepDims() const { return this->primitive_->value_as_ReduceGrad()->keepDims(); }
int ReduceGrad::GetMode() const { return this->primitive_->value_as_ReduceGrad()->mode(); }
bool ReduceGrad::GetReduceGradToEnd() const { return this->primitive_->value_as_Reduce()->ReduceGradGradGradToEnd(); }
int ReduceGrad::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_ReduceGrad();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_ReduceGrad return nullptr";
    return RET_ERROR;
  }
  std::vector<int32_t> axes;
  if (attr->axes() != nullptr) {
    for (int i = 0; i < static_cast<int>(attr->axes()->size()); i++) {
      axes.push_back(attr->axes()->data()[i]);
    }
  }
  auto val_offset = schema::CreateReduceGradDirect(*fbb, &axes, attr->keepDims(), attr->mode());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_ReduceGrad, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}
#endif

}  // namespace lite
}  // namespace mindspore
