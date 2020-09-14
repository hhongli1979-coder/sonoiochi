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

#include "src/ops/gather_grad.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/tensor.h"

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int GatherGrad::GetAxis() const { return this->primitive_->value.AsGather()->axis; }
int GatherGrad::GetBatchDims() const { return this->primitive_->value.AsGather()->batchDims; }

void GatherGrad::SetAxis(int axis) { this->primitive_->value.AsGather()->axis = axis; }
void GatherGrad::SetBatchDims(int batch_dims) { this->primitive_->value.AsGather()->batchDims = batch_dims; }

int GatherGrad::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) {
  if (this->primitive_ == nullptr) {
    this->primitive_ = new (std::nothrow) schema::PrimitiveT;
    if (this->primitive_ == nullptr) {
      MS_LOG(ERROR) << "new primitiveT failed";
      return RET_ERROR;
    }
    this->primitive_->value.type = schema::PrimitiveType_GatherGrad;
  }
  if (this->primitive_->value.type != schema::PrimitiveType_GatherGrad) {
    MS_LOG(ERROR) << "Primitive type is error :" << this->primitive_->value.type;
    return RET_ERROR;
  }
  if (this->primitive_->value.value == nullptr) {
    auto attr = new (std::nothrow) schema::GatherGradT();
    if (attr == nullptr) {
      MS_LOG(ERROR) << "new primitiveT value failed";
      return RET_ERROR;
    }
    attr->axis = GetValue<int>(prim.GetAttr("axis"));
    attr->batchDims = GetValue<int>(prim.GetAttr("batchDims"));
    this->primitive_->value.value = attr;
    if (this->primitive_->value.value == nullptr) {
      MS_LOG(ERROR) << "primitive value is nullptr";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

#else
int GatherGrad::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_GatherGrad();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_GatherGrad return nullptr";
    return RET_ERROR;
  }

  auto val_offset = schema::CreateGatherGrad(*fbb, attr->axis(), attr->batchDims());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_GatherGrad, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}
int GatherGrad::GetAxis() const { return this->primitive_->value_as_GatherGrad()->axis(); }
int GatherGrad::GetBatchDims() const { return this->primitive_->value_as_GatherGrad()->batchDims(); }

#endif
}  // namespace lite
}  // namespace mindspore
