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

#include "cinclude/tensor.h"
#include "common_c/mslog.h"
#include "csrc/op_common.h"
#include "cinclude/errorcode.h"
#include "common_c/common.h"
#include "csrc/runtime/allocator.h"

namespace mindspore {
namespace predict_c {
Tensor *Tensor::CopyFromTensorDef(const TensorDef *tensordef) {
  if (tensordef == nullptr) {
    MS_LOGE("tensordef is null");
    return nullptr;
  }

  Vector<int64_t> dims;

  if(tensordef->dims() != nullptr){
    for (uint32_t j = 0; j < tensordef->dims()->size(); j++) {
      dims.push_back(tensordef->dims()->data()[j]);
    }
  }


  Tensor* tensor = new Tensor(tensordef->dataType(), dims, tensordef->format());
  if (tensor == nullptr) {
    MS_LOGE("new Tensor failed");
    return nullptr;
  }

  if (tensordef->refCount() == MSCONST_WEIGHT_REFCOUNT && tensordef->data() != nullptr &&
      tensordef->data()->size() > 0) {

    if (dims.size() < 1) { // scalar type
      tensor->dims.resize(1);
      tensor->dims[0] = 1;
    }
    auto ret = tensor->MallocData();
    if (ret != RET_OK) {
      MS_LOGE("malloc data fail,datasize %zu", tensor->GetDataSize());
      return nullptr;
    }
    auto tensorData = tensordef->data()->data();
    (void)memcpy(tensor->GetData(), tensorData, tensordef->data()->size());
  }
  tensor->refCount = tensordef->refCount();
  tensor->type = tensordef->dataType();
  if (tensordef->quantParams() != nullptr) {
    for (auto quantParam : *tensordef->quantParams()) {
      auto quantArg = std::unique_ptr<QuantArg>(new QuantArg);
      if (quantParam == nullptr) {
        quantArg->scale = 1.0f;
        quantArg->zeroPoint = 0;
      } else {
        quantArg->scale = quantParam->scale();
        quantArg->zeroPoint = quantParam->zeroPoint();
      }
      tensor->AddQuantParam(*quantArg);
    }
  }
  return tensor;
}

Tensor::Tensor(DataType dt, const Vector<int64_t> &dims_,
               Format format_, Allocator* alloc):format(format_), type(dt), dims(dims_), refCount(0), data(nullptr){

}

Tensor::~Tensor() {
  if(data != NULL){
    Allocator::GetInstance()->Free(data);
  }
  data = NULL;
  refCount = -1;
}


Tensor::Tensor(const Tensor &that) {

  this->format = that.format;
  this->type = that.type;
  this->dims = that.dims;
  this->refCount = 0;
  if(that.data){
    MallocData();
    memcpy(this->data, that.data, GetDataSize());
  }
  //copy quant param
}


void *Tensor::GetData() const { return data; }

DataType Tensor::GetDataType() const {
  return type;
}

void Tensor::SetStride() {}

int Tensor::GetNDim() const { return dims.size(); }

size_t Tensor::DataWidth(mindspore::predict_c::DataType dt) {
  switch(dt){
    case DataType_DT_FLOAT16:
    case DataType_DT_INT16:
    case DataType_DT_UINT16:
      return 2;
    case DataType_DT_INT8:
    case DataType_DT_UINT8:
      return 1;
    case DataType_DT_INT32:
    case DataType_DT_UINT32:
    case DataType_DT_FLOAT:
      return 4;
    case DataType_DT_INT64:
     return 8;
    default:
      assert(0);
  }
  return 0;
}


Vector<int64_t> Tensor::GetDims() const {
  return dims;
}

size_t Tensor::GetShapeSize() const {
  size_t size = 1;
  for (int i = 0; i < dims.size(); i++) {
    size *= dims[i];
  }

  return size;
}

size_t Tensor::GetElementSize() const {
  if (format == Format_NC4HW4) {
    size_t size = 1;
    for (int i = 0; i < dims.size(); i++) {
      auto var = dims[i];
      if (i == 1) {
        var = UP_DIV(var, 4) * 4;
      }
      size *= var;
    }
    return size;
  } else {
    size_t size = 1;
    for (int i = 0; i < dims.size(); i++) {
      size *= dims[i];
    }

    return size;
  }
}

size_t Tensor::GetDataSize() const {
  size_t size = GetElementSize();

  size *= DataWidth(type);
  return size;
}

int Tensor::MallocData() {
  assert(refCount >= 0);
  if(data != NULL){
    Allocator::GetInstance()->Free(data);
  }
  data = Allocator::GetInstance()->Malloc(GetDataSize());
  return RET_OK;
}

int Tensor::ReallocData() {
  assert(refCount >= 0);
  if(data != NULL){
    Allocator::GetInstance()->Free(data);
  }
  data = Allocator::GetInstance()->Malloc(GetDataSize());
  return RET_OK;
}

void Tensor::FreeData() {
  refCount--;
  if(refCount <= 0 && data != NULL){
    Allocator::GetInstance()->Free(data);
    data = NULL;
  }
}

void Tensor::ResetData() {
  Allocator::GetInstance()->Free(data);
  data = NULL;
}

bool Tensor::CompareShape(const Tensor &dst) {
  return (dims == dst.GetDims());
}

bool Tensor::CompareShape(const Vector<int64_t> &other) {
  return (dims == other);
}

int64_t Tensor::Height() const {
  MS_ASSERT(this->format == Format_NHWC || this->format == Format_NCHW || this->format == Format_NC4HW4 ||
            this->format == Format_HWCK || this->format == Format_HWKC || this->format == Format_CKHW ||
            this->format == Format_KCHW);
  MS_ASSERT(dims.size() == 4);
  switch (this->format) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_CKHW:
    case Format_NC4HW4:
      return dims[NCHW_H];
    case Format_NHWC:
      return dims[NHWC_H];
    case Format_HWCK:
    case Format_HWKC:
      return dims[HWCK_H];
    default:
      MS_LOGE("Unsupported format: %d", this->format);
      return -1;
  }
}

int64_t Tensor::Width() const {
  MS_ASSERT(this->format == Format_NHWC || this->format == Format_NCHW || this->format == Format_NC4HW4 ||
            this->format == Format_HWCK || this->format == Format_HWKC || this->format == Format_CKHW ||
            this->format == Format_KCHW);
  MS_ASSERT(dims.size() == 4);
  switch (this->format) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_CKHW:
    case Format_NC4HW4:
      return dims[NCHW_W];
    case Format_NHWC:
      return dims[NHWC_W];
    case Format_HWCK:
    case Format_HWKC:
      return dims[HWCK_W];
    default:
      MS_LOGE("Unsupported format: %d", this->format);
      return -1;
  }
}

int64_t Tensor::Channel() const {
  MS_ASSERT(this->format == Format_NHWC || this->format == Format_NCHW || this->format == Format_NC4HW4 ||
            this->format == Format_HWCK || this->format == Format_HWKC || this->format == Format_CKHW ||
            this->format == Format_KCHW);
  MS_ASSERT(dims.size() == 4);
  switch (this->format) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_NC4HW4:
      return dims[NCHW_C];
    case Format_NHWC:
    case Format_HWKC:
      return dims[NHWC_C];
    case Format_HWCK:
      return dims[HWCK_C];
    case Format_CKHW:
      return dims[CKHW_C];
    default:
      MS_LOGE("Unsupported format: %d", this->format);
      return -1;
  }
}

int64_t Tensor::Batch() const {
  MS_ASSERT(this->format == Format_NHWC || this->format == Format_NCHW || this->format == Format_NC4HW4 ||
            this->format == Format_HWCK || this->format == Format_HWKC || this->format == Format_CKHW ||
            this->format == Format_KCHW);
  MS_ASSERT(dims.size() == 4);
  switch (this->format) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_NC4HW4:
    case Format_NHWC:
      return dims[NCHW_N];
    case Format_HWKC:
      return dims[HWKC_K];
    case Format_HWCK:
      return dims[HWCK_K];
    case Format_CKHW:
      return dims[CKHW_K];
    default:
      MS_LOGE("Unsupported format: %d", this->format);
      return -1;
  }
}

int64_t Tensor::Stride(int index) const {
  
  int64_t stride = 1;
  for (int i = index + 1; i < dims.size(); i++) {
    stride *= dims[i];
  }
  return stride;
}

void Tensor::SetDims(const Vector<int64_t> &dims) {
  this->dims = dims;
}

size_t Tensor::GetNC4HW4ElementSize(bool isNhwc) {
  int alignIndex = 1;
  if (isNhwc) {
    alignIndex = 3;
  }

  size_t size = 1;
  for (int i = 0; i < dims.size(); i++) {
    auto var = static_cast<size_t>(dims[i]);
    if (i == alignIndex) {
      var = MSGN_UP4(var);
    }
    size *= var;
  }
  return size;
}

size_t Tensor::GetNC4HW4DataSize(bool isNhwc) {
  size_t size = GetNC4HW4ElementSize(isNhwc);

  size *= DataWidth(type);
  return size;
}

void Tensor::AddQuantParam(const QuantArg &quantArg) { this->quantParams.push_back(quantArg); }

Vector<QuantArg> Tensor::GetQuantParams() const { return this->quantParams; }
}  // namespace predict_c
}  // namespace mindspore
