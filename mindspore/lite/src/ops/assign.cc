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

#include "src/ops/assign.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/tensor.h"
namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int Assign::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitive error";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_Assign;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_Assign) {
    MS_LOG(ERROR) << "PrimitiveType_Assign primitive value type :  "
                  << schema::EnumNamePrimitiveType(primitive_->value.type) << "is  not equal"
                  << schema::EnumNamePrimitiveType(schema::PrimitiveType_Assign);
    return RET_ERROR;
  }
  return RET_OK;
}
#else
int Assign::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_Assign();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_Assign return nullptr";
    return RET_ERROR;
  }
  auto val_offset = schema::CreateAssign(*fbb);
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_Assign, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}
#endif
int Assign::InferShape(std::vector<Tensor *> inputs_, std::vector<Tensor *> outputs_) {
  Tensor *x = inputs_[0];
  Tensor *y = inputs_[1];
  Tensor *out = outputs_[0];
  std::vector<int> x_shape = x->shape();
  std::vector<int> y_shape = y->shape();
  if (x_shape != y_shape) {
    MS_LOG(ERROR) << "no matched shape of x and y";
    return RET_ERROR;
  }
  std::vector<int> output_shape(y_shape.size());
  for (int i = 0; i < (int)(y_shape.size()); i++) {
    output_shape[i] = y_shape[i];
  }
  out->set_shape(output_shape);
  out->SetFormat(y->GetFormat());
  out->set_data_type(y->data_type());
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
