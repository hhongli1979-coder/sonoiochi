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

#include "minddata/dataset/core/constants.h"
#include "minddata/dataset/core/data_type.h"
#include "minddata/dataset/include/de_tensor.h"
#include "minddata/dataset/include/type_id.h"
#include "mindspore/core/ir/dtype/type_id.h"
#include "mindspore/lite/include/ms_tensor.h"
#include "utils/hashing.h"
#ifndef ENABLE_ANDROID
#include "utils/log_adapter.h"
#else
#include "mindspore/lite/src/common/log_adapter.h"
#endif

namespace mindspore {
namespace dataset {

DETensor::DETensor(std::shared_ptr<dataset::Tensor> tensor_impl)
    : tensor_impl_(tensor_impl),
      name_("MindDataTensor"),
      type_(ToMSType(tensor_impl_->type())),
      shape_(tensor_impl_->shape().AsVector()) {}

const std::string &DETensor::Name() const { return name_; }

enum mindspore::DataType DETensor::DataType() const {
  MS_EXCEPTION_IF_NULL(tensor_impl_);
  return ToMSType(tensor_impl_->type());
}

size_t DETensor::DataSize() const {
  MS_EXCEPTION_IF_NULL(tensor_impl_);
  return tensor_impl_->SizeInBytes();
}

const std::vector<int64_t> &DETensor::Shape() const { return shape_; }

std::unique_ptr<uint8_t[]> DETensor::Data() const {
  auto size = tensor_impl_->SizeInBytes();
  auto result = std::make_unique<uint8_t[]>(size);
  auto ret = memcpy_s(result.get(), size, tensor_impl_->GetBuffer(), size);
  if (ret != 0) {
    MS_LOG(ERROR) << "Set data memcpy_s failed, size = " << size << " ret = " << ret;
    return nullptr;
  }
  return result;
}

void *DETensor::MutableData() {
  MS_EXCEPTION_IF_NULL(tensor_impl_);
  return tensor_impl_->GetMutableBuffer();
}

bool DETensor::IsDevice() const { return false; }

std::shared_ptr<mindspore::MSTensor::Impl> DETensor::Clone() const { return std::make_shared<DETensor>(tensor_impl_); }

// Helper function to convert Type from DE to MS
enum mindspore::DataType DETensor::ToMSType(dataset::DataType type) {
  switch (dataset::DataType::Type(type)) {
    case dataset::DataType::DE_BOOL:
      return mindspore::DataType::kMsBool;
    case dataset::DataType::DE_INT8:
      return mindspore::DataType::kMsInt8;
    case dataset::DataType::DE_INT16:
      return mindspore::DataType::kMsInt16;
    case dataset::DataType::DE_INT32:
      return mindspore::DataType::kMsInt32;
    case dataset::DataType::DE_INT64:
      return mindspore::DataType::kMsInt64;
    case dataset::DataType::DE_UINT8:
      return mindspore::DataType::kMsUint8;
    case dataset::DataType::DE_UINT16:
      return mindspore::DataType::kMsUint16;
    case dataset::DataType::DE_UINT32:
      return mindspore::DataType::kMsUint32;
    case dataset::DataType::DE_UINT64:
      return mindspore::DataType::kMsUint64;
    case dataset::DataType::DE_FLOAT16:
      return mindspore::DataType::kMsFloat16;
    case dataset::DataType::DE_FLOAT32:
      return mindspore::DataType::kMsFloat32;
    case dataset::DataType::DE_FLOAT64:
      return mindspore::DataType::kMsFloat64;
    default:
      return mindspore::DataType::kMsUnknown;
  }
}

// Helper function to convert Type from MS to DE
dataset::DataType DETensor::ToDEType(enum mindspore::DataType type) {
  switch (type) {
    case mindspore::DataType::kMsBool:
      return dataset::DataType(dataset::DataType::DE_BOOL);
    case mindspore::DataType::kMsInt8:
      return dataset::DataType(dataset::DataType::DE_INT8);
    case mindspore::DataType::kMsInt16:
      return dataset::DataType(dataset::DataType::DE_INT16);
    case mindspore::DataType::kMsInt32:
      return dataset::DataType(dataset::DataType::DE_INT32);
    case mindspore::DataType::kMsInt64:
      return dataset::DataType(dataset::DataType::DE_INT64);
    case mindspore::DataType::kMsUint8:
      return dataset::DataType(dataset::DataType::DE_UINT8);
    case mindspore::DataType::kMsUint16:
      return dataset::DataType(dataset::DataType::DE_UINT16);
    case mindspore::DataType::kMsUint32:
      return dataset::DataType(dataset::DataType::DE_UINT32);
    case mindspore::DataType::kMsUint64:
      return dataset::DataType(dataset::DataType::DE_UINT64);
    case mindspore::DataType::kMsFloat16:
      return dataset::DataType(dataset::DataType::DE_FLOAT16);
    case mindspore::DataType::kMsFloat32:
      return dataset::DataType(dataset::DataType::DE_FLOAT32);
    case mindspore::DataType::kMsFloat64:
      return dataset::DataType(dataset::DataType::DE_FLOAT64);
    default:
      return dataset::DataType(dataset::DataType::DE_UNKNOWN);
  }
}

}  // namespace dataset
}  // namespace mindspore
