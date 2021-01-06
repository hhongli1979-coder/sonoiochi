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
#include "include/api/types.h"
#include <numeric>
#include "include/api/status.h"
#include "src/tensor.h"

namespace mindspore::api {
const char *kDeviceTypeAscend310 = "Ascend310";
const char *kDeviceTypeAscend910 = "Ascend910";

class DataImpl {
 public:
  DataImpl() : data_() {}
  ~DataImpl() = default;
  DataImpl(const void *data, size_t data_len) { SetData(data, data_len); }

  const void *Data() const { return data_.data(); }
  void *MutableData() { return data_.data(); }
  size_t DataSize() const { return data_.size(); }

  bool ResizeData(size_t data_len) {
    data_.resize(data_len);
    return true;
  }

  bool SetData(const void *data, size_t data_len) {
    ResizeData(data_len);
    if (DataSize() != data_len) {
      MS_LOG(ERROR) << "Set data failed, tensor current data size " << DataSize() << " not match data len " << data_len;
      return false;
    }

    if (data == nullptr) {
      return data_len == 0;
    }

    if (MutableData() == nullptr) {
      MS_LOG(ERROR) << "Set data failed, data len " << data_len;
      return false;
    }

    auto ret = memcpy(MutableData(), data, data_len);
    if (ret != 0) {
      MS_LOG(ERROR) << "Set data memcpy failed, ret = " << ret;
      return false;
    }
    return true;
  }

 protected:
  std::vector<uint8_t> data_;
};

class Buffer::Impl : public DataImpl {
 public:
  Impl() : DataImpl() {}
  ~Impl() = default;
  Impl(const void *data, size_t data_len) : DataImpl(data, data_len) {}
};

class Tensor::Impl{
 public:
  Impl() {}
  ~Impl() = default;
  Impl(const std::string &name, api::DataType type, const std::vector<int64_t> &shape, const void *data,
       size_t data_len)  {
    MS_LOG(ERROR) << "Unsupported feature. ";
  }

  const void *Data() const {
    if (tensor_ != nullptr) {
      return tensor_->data_c();
    }
    MS_LOG(ERROR) << "Invalid tensor.";
    return nullptr;
  }
  void *MutableData() {
    if (tensor_ != nullptr) {
      return tensor_->MutableData();
    }
    MS_LOG(ERROR) << "Invalid tensor.";
    return nullptr;
  }
  size_t DataSize() const {
    if (tensor_ != nullptr) {
      return tensor_->Size();
    }
    MS_LOG(ERROR) << "Invalid tensor.";
    return 0;
  }

  bool ResizeData(size_t data_len) {
    MS_LOG(ERROR) << "Unsupported feature. ";
    return false;
  }
  bool SetData(const void *data, size_t data_len) {
    MS_LOG(ERROR) << "Unsupported feature. ";
    return false;
  }
  bool SetData(void *data) {
    if (tensor_ != nullptr) {
      tensor_->set_data(data);
      return true;
    }
    MS_LOG(ERROR) << "Invalid tensor.";
    return false;
  }

  const std::string &Name() const {
    static std::string empty = "";
    MS_LOG(ERROR) << "Unsepported feature.";
    return empty;
  }
  void SetName(const std::string &name) {
    MS_LOG(ERROR) << "Unsepported feature.";
  }

  api::DataType DataType() const {
    MS_LOG(ERROR) << "Invalid type.";
    return kMsUnknown;
  }

  void SetDataType(api::DataType type) {
    MS_LOG(ERROR) << "Invalid type. ";
  }

  void SetShape(const std::vector<int64_t> &shape) {
    MS_LOG(ERROR) << "Unsepported feature.";
  }
  const std::vector<int64_t> &Shape() const {
    static std::vector<int64_t> empty;
    MS_LOG(ERROR) << "Unsepported feature.";
    return empty;
  }
  int64_t ElementNum() const {
    MS_LOG(ERROR) << "Unsepported feature.";
    return 0;
  }

  static int GetTypeSize(api::DataType type) {
    MS_LOG(ERROR) << "Unsupported feature. ";
    return 0;
  }

  std::shared_ptr<lite::Tensor> GetLiteTensor() {
    return tensor_;
  }

  Status SetLiteTensor(std::shared_ptr<lite::Tensor> tensor) {
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Unsupported feature. ";
      return FAILED;
    }
    tensor_ = tensor;
    return SUCCESS;
  }

 private:
  std::shared_ptr<lite::Tensor> tensor_;
};

Tensor::Tensor() : impl_(std::make_shared<Impl>()) {}
Tensor::Tensor(const std::string &name, api::DataType type, const std::vector<int64_t> &shape, const void *data,
               size_t data_len)
    : impl_(std::make_shared<Impl>(name, type, shape, data, data_len)) {}
Tensor::~Tensor() = default;

Tensor Tensor::Clone() const {
  Tensor ret;
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    ret.impl_ = nullptr;
    return ret;
  }
  ret.impl_ = std::make_shared<Impl>(*impl_);
  return ret;
}

const std::string &Tensor::Name() const {
  static std::string empty = "";
  MS_LOG(ERROR) << "Unsepported feature.";
  return empty;
}

void Tensor::SetName(const std::string &name) {
  MS_LOG(ERROR) << "Unsepported feature.";
  return;
}

DataType Tensor::DataType() const {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return kMsUnknown;
  }
  return impl_->DataType();
}

void Tensor::SetDataType(api::DataType type) {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return;
  }
  impl_->SetDataType(type);
}

const std::vector<int64_t> &Tensor::Shape() const {
  static std::vector<int64_t> empty;
  MS_LOG(ERROR) << "Unsepported feature.";
  return empty;
}

void Tensor::SetShape(const std::vector<int64_t> &shape) {
  MS_LOG(ERROR) << "Unsepported feature.";
  return;
}

const void *Tensor::Data() const {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return nullptr;
  }
  return impl_->Data();
}

void *Tensor::MutableData() {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return nullptr;
  }
  return impl_->MutableData();
}

size_t Tensor::DataSize() const {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return 0;
  }
  return impl_->DataSize();
}

bool Tensor::ResizeData(size_t data_len) {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return false;
  }
  return impl_->ResizeData(data_len);
}

bool Tensor::SetData(const void *data, size_t data_len) {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return false;
  }
  return impl_->SetData(data, data_len);
}

int64_t Tensor::ElementNum() const {
  MS_LOG(ERROR) << "Unsepported feature.";
  return 0;
}

int Tensor::GetTypeSize(api::DataType type) { return Impl::GetTypeSize(type); }

Buffer::Buffer() : impl_(std::make_shared<Impl>()) {}
Buffer::Buffer(const void *data, size_t data_len) : impl_(std::make_shared<Impl>(data, data_len)) {}
Buffer::~Buffer() = default;

Buffer Buffer::Clone() const {
  Buffer ret;
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    ret.impl_ = nullptr;
    return ret;
  }
  ret.impl_ = std::make_shared<Impl>(*impl_);
  return ret;
}

const void *Buffer::Data() const {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return nullptr;
  }
  return impl_->Data();
}

void *Buffer::MutableData() {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return nullptr;
  }
  return impl_->MutableData();
}

size_t Buffer::DataSize() const {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return 0;
  }
  return impl_->DataSize();
}

bool Buffer::ResizeData(size_t data_len) {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return false;
  }
  return impl_->ResizeData(data_len);
}

bool Buffer::SetData(const void *data, size_t data_len) {
  if (impl_ == nullptr) {
  MS_LOG(ERROR) << "Invalid tensor inpmlement.";
    return false;
  }
  return impl_->SetData(data, data_len);
}
}  // namespace mindspore::api
