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

#include <string>
#include "src/train/train_model_impl.h"
#include "src/train/ops/train_ops.h"
#include "schema/model_generated.h"
#include "utils/log_adapter.h"


namespace mindspore::lite::train {

TrainModelImpl* TrainModelImpl::Import(const char *model_buf, size_t size) {
  MS_EXCEPTION_IF_NULL(model_buf);
  flatbuffers::Verifier verify((const uint8_t *)model_buf, size);
  if (!schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(ERROR) << "The buffer is invalid and fail to create graph.";
    return nullptr;
  }
  auto *inner_model_buf = new (std::nothrow) char[size];
  if (inner_model_buf == nullptr) {
    MS_LOG(ERROR) << "new model buf fail.";
    return nullptr;
  }
  memcpy(inner_model_buf, model_buf, size);
  auto model = new (std::nothrow) TrainModelImpl(inner_model_buf, size);
  if (model == nullptr) {
    MS_LOG(ERROR) << "Create modelImpl failed";
    return nullptr;
  }
  auto ret = model->BuildOps();
  if (0 != ret) {
    MS_LOG(ERROR) << "BuildOps failed";
    return nullptr;
  }
  return model;
}

void* TrainModelImpl::ExportToBuf(void* buf, size_t* len) const {
  MS_EXCEPTION_IF_NULL(buf);
  MS_EXCEPTION_IF_NULL(len);

  if (*len < buf_size_) {
    MS_LOG(ERROR) << "Buffer is too smalle, Export Failed";
    return nullptr;
  }
  memcpy(buf, model_buf_, buf_size_);
  *len = buf_size_;
  return buf;
}

lite::Primitive *TrainModelImpl::CopyPrimitive(const schema::Primitive *srcPrim) {
  MS_EXCEPTION_IF_NULL(srcPrim);
  auto op_type = srcPrim->value_type();
  switch (op_type) {
    case schema::PrimitiveType_BiasGrad:
      return new lite::BiasGrad(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_SoftmaxCrossEntropy:
      return new lite::SoftmaxCrossEntropy(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_ApplyMomentum:
      return new lite::ApplyMomentum(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_ActivationGrad:
      return new lite::ActivationGrad(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_TupleGetItem:
      return new lite::TupleGetItem(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_Depend:
      return new lite::Depend(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_Flatten:
      return new lite::ReshapeGrad(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_make_tuple:
      return new lite::MakeTuple(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_BNGradInput:
      return new lite::BNGradInput(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_Conv2DGradFilter:
      return new lite::Conv2DGradFilter(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_Conv2DGradInput:
      return new lite::Conv2DGradInput(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_PoolingGrad:
      return new lite::PoolingGrad(const_cast<schema::Primitive *>(srcPrim));
    case schema::PrimitiveType_PowerGrad:
      return new lite::PowerGrad(const_cast<schema::Primitive *>(srcPrim));  
    default:
      break;
  }
  return ModelImpl::CopyPrimitive(srcPrim);
}

// lite::Primitive *TrainModelImpl::GetOp(const std::string &name) const { }

}  // namespace mindspore::lite::train
