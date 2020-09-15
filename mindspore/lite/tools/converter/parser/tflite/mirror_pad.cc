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

#include "src/ops/mirror_pad.h"

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int MirrorPad::GetMirrorPadMode() const { return this->primitive_->value.AsMirrorPad()->mirrorPadMode; }
void MirrorPad::SetMirrorPadMode(int mirror_pad_mode) {
  this->primitive_->value.AsMirrorPad()->mirrorPadMode = (schema::MirrorPadMode)mirror_pad_mode;
}

#else

int MirrorPad::GetMirrorPadMode() const { return this->primitive_->value_as_MirrorPad()->mirrorPadMode(); }

int MirrorPad::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_MirrorPad();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_MirrorPad return nullptr";
    return RET_ERROR;
  }
  auto val_offset = schema::CreateMirrorPad(*fbb, attr->mirrorPadMode());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_MirrorPad, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}
#endif
int MirrorPad::InferShape(std::vector<Tensor *> inputs, std::vector<Tensor *> outputs) {
  MS_ASSERT(this->primitive_ != nullptr);
  if (this->primitive_ == nullptr) {
    return RET_NULL_PTR;
  }

  auto input = inputs.front();
  if (input == nullptr) {
    return RET_NULL_PTR;
  }
  auto output = outputs.front();
  if (output == nullptr) {
    return RET_NULL_PTR;
  }
  output->SetFormat(input->GetFormat());
  output->set_data_type(input->data_type());
  if (!GetInferFlag()) {
    return RET_OK;
  }

  auto input_shape = input->shape();
  std::vector<int> output_shape;
  auto padding_tensor = inputs.at(1);
  MS_ASSERT(padding_tensor->ElementsNum() == (input->shape().size() * 2));
  if (padding_tensor->data_type() == kNumberTypeInt32) {
    auto padding_ptr = reinterpret_cast<int32_t *>(padding_tensor->MutableData());
    for (size_t i = 0; i < input_shape.size(); i++) {
      auto shape = input_shape[i] + padding_ptr[2 * i] + padding_ptr[2 * i + 1] ;
      output_shape.push_back(shape);
    }
  } else if (padding_tensor->data_type() == kNumberTypeInt64) {
    auto padding_ptr = reinterpret_cast<int64_t *>(padding_tensor->MutableData());
    for (size_t i = 0; i < input_shape.size(); i++) {
      auto shape = input_shape[i] + padding_ptr[2 * i] + padding_ptr[2 * i + 1] ;
      output_shape.push_back(shape);
    }
  } else {
    MS_LOG_ERROR << "error mirror pad type, must be int32 or int64";
    return RET_ERROR;
  }

  output->set_shape(output_shape);
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
