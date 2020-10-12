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

#include "src/ops/square.h"

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE

int Square::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed!";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_Square;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_Square) {
    MS_LOG(ERROR) << "primitve type is error, " << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    schema::SquareT *attr = new (std::nothrow) schema::SquareT();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new square attr failed!";
      return RET_ERROR;
    }
    this->primitive_->value.value = attr;
  }
  return RET_OK;
}

#else
int Square::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);

  auto val_offset = schema::CreateSquare(*fbb);
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_Square, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}
#endif
int Square::InferShape(std::vector<Tensor *> inputs_, std::vector<Tensor *> outputs_) {
  MS_ASSERT(this->primitive_ != nullptr);
  if (inputs_.size() != 1) {
    MS_LOG(ERROR) << "invaild input size";
    return RET_ERROR;
  }
  auto *in_tensor = inputs_.front();
  outputs_.front()->set_data_type(in_tensor->data_type());
  outputs_.front()->SetFormat(in_tensor->GetFormat());
  if (!GetInferFlag()) {
    return RET_OK;
  }
  auto in_shape = in_tensor->shape();
  outputs_.front()->set_shape(in_shape);
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
