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

#ifndef MINDSPORE_LITE_SRC_IR_TENSOR_H_
#define MINDSPORE_LITE_SRC_IR_TENSOR_H_

#include <memory>
#include <vector>
#include "ir/meta_tensor.h"
#include "include/ms_tensor.h"
#include "ir/dtype/type.h"
#include "src/runtime/allocator.h"
#include "schema/model_generated.h"

namespace mindspore {
namespace lite {
namespace tensor {

struct QuantArg {
  double scale;
  int32_t zeroPoint;
};

class Tensor : public mindspore::tensor::MetaTensor {
 public:
  Tensor() : MetaTensor() {}

  Tensor(const TypeId data_type, const std::vector<int> &shape, const schema::Format &format = schema::Format_NHWC,
         schema::NodeType tensorType = schema::NodeType_Parameter);

  Tensor(const TypePtr &type_ptr, const std::vector<int> &shape, const schema::Format &format = schema::Format_NHWC,
         schema::NodeType tensorType = schema::NodeType_Parameter);

  Tensor(const Tensor &tensor);

  ~Tensor() override;

  int CopyTensorData(const Tensor &srcTensor);

  int CopyTensor(const Tensor &srcTensor, bool copyData = false);

  MS_DECLARE_PARENT(Tensor, MetaTensor)

  virtual Tensor &operator=(const Tensor &tensor);

  virtual bool operator==(const Tensor &tensor);

  bool operator==(const Value &other) const override;

  int32_t Batch() const;

  int32_t Channel() const;

  int32_t Height() const;

  int32_t Width() const;

  int32_t ElementsC4Num() const { return Batch() * Height() * Width() * ((Channel() + 3) / 4 * 4); }

  int DataSize() const { return this->ElementsNum(); }

  size_t Size() const {
    int32_t size = (format_ == schema::Format_NC4HW4 || format_ == schema::Format_NHWC4) ? ElementsC4Num()
                                                                                         : MetaTensor::ElementsNum();
    return size * GetTypeByte(TypeIdToType(this->data_type_));
  }

  int MallocData(mindspore::lite::Allocator *allocator = nullptr) {
    if (nullptr != this->data_) {
      return 0;
    }
    if (nullptr == allocator) {
      this->data_ = malloc(this->Size());
    } else {
      this->data_ = allocator->Malloc(this->Size());
    }
    if (nullptr == this->data_) {
      MS_LOG(ERROR) << "Malloc tensor data failed";
      return -1;
    }

    return 0;
  }

  int FreeData(mindspore::lite::Allocator *allocator = nullptr) {
    if (nullptr == this->data_) {
      return 0;
    }
    if (nullptr == allocator) {
      free(this->data_);
    } else {
      allocator->Free(this->data_);
      this->data_ = nullptr;
    }

    return 0;
  }

  void *Data() { return data_; }

  void SetData(void *data) { this->data_ = data; }

  schema::NodeType TensorType() { return this->tensorType; }

  void SetFormat(schema::Format format) { this->format_ = format; }

  schema::Format GetFormat() { return this->format_; }

  size_t RefCount() { return this->refCount; }

  void SetRefCount(size_t refCount) { this->refCount = refCount; }

  void decRefCount() { this->refCount--; }

  std::string ToString() const override;

  void AddQuantParam(const tensor::QuantArg &quant_arg);

  std::vector<tensor::QuantArg> GetQuantParams() const;

 protected:
  void *data_ = nullptr;
  void *device_data_ = nullptr;
  schema::NodeType tensorType;
  schema::Format format_;
  size_t refCount = 0;
  std::vector<tensor::QuantArg> quant_params_;
};

class LiteTensor : public mindspore::tensor::MSTensor {
 public:
  LiteTensor();

  LiteTensor(TypeId data_type, const std::vector<int> &shape);

  explicit LiteTensor(tensor::Tensor *tensor_ptr);

  ~LiteTensor() override;

  TypeId data_type() const override;

  TypeId set_data_type(const TypeId data_type) override;

  std::vector<int> shape() const override;

  size_t set_shape(const std::vector<int> &shape) override;

  int DimensionSize(size_t index) const override;

  int ElementsNum() const override;

  std::size_t hash() const override;

  tensor::Tensor *tensor() const;

  size_t Size() const override;

  void *MutableData() const override;

  void SetTensorImpl(tensor::Tensor *tensor);

 protected:
  tensor::Tensor *tensor_impl_;
};

using TensorPtr = std::shared_ptr<tensor::Tensor>;
}  // namespace tensor
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_IR_TENSOR_H_
