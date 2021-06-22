/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_
#define MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_

#include "include/kernel.h"
#include "src/common/log_adapter.h"
#include "include/errorcode.h"
#include "include/NvInfer.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::lite {
struct InferDeleter {
  template <typename T>
  void operator()(T *obj) const {
    if (obj) {
      obj->destroy();
    }
  }
};

template <typename T>
using TensorrtUniquePtr = std::unique_ptr<T, InferDeleter>;

class TensorRTOp {  // :: baseop
 public:
  TensorRTOp() {}
  TensorRTOp(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
             const std::vector<tensor::MSTensor *> &out_tensors, std::string name)
      : op_primitive(primitive), in_tensors(std::move(in_tensors)), out_tensors(out_tensors), op_name(name) {
    if (primitive != nullptr) {
      this->type_ = primitive->value_type();
    }
  }

  virtual ~TensorRTOp() {}

  virtual int IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                        const std::vector<tensor::MSTensor *> &out_tensors) = 0;

  virtual int AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) = 0;

  const schema::Primitive *GetPrimitive();

  void SetLayer(nvinfer1::ILayer *layer);

  void AddInnerInTensors(nvinfer1::ITensor *tensor);

  void AddInnerOutTensors(nvinfer1::ITensor *tensor);

  std::vector<nvinfer1::ITensor *> &GetInnerOutTensor();

  std::vector<nvinfer1::ITensor *> &GetInnerInTensors();

  std::string GetOpName();

  std::vector<tensor::MSTensor *> &inputs();

  std::vector<tensor::MSTensor *> &outputs();

  schema::PrimitiveType type() const;

  void set_in_ops(const std::vector<TensorRTOp *> &in_ops);

  void set_out_ops(const std::vector<TensorRTOp *> &out_ops);

  const std::vector<TensorRTOp *> &in_ops() const;

  const std::vector<TensorRTOp *> &out_ops() const;

 protected:
  std::vector<nvinfer1::ILayer *> layers_;

  const schema::Primitive *op_primitive = nullptr;

  std::vector<tensor::MSTensor *> in_tensors;

  std::vector<tensor::MSTensor *> out_tensors;

  std::vector<nvinfer1::ITensor *> tensorrt_in_tensors_;

  std::vector<nvinfer1::ITensor *> tensorrt_out_tensors_;

  std::vector<TensorRTOp *> in_ops_;

  std::vector<TensorRTOp *> out_ops_;

  std::string op_name;

  schema::PrimitiveType type_ = schema::PrimitiveType_NONE;
};

template <class T>
TensorRTOp *GetTensorRTOp(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                          const std::vector<tensor::MSTensor *> &out_tensors, std::string name) {
  auto *op = new (std::nothrow) T(primitive, in_tensors, out_tensors, name);
  if (op == nullptr) {
    MS_LOG(ERROR) << "op is nullptr.";
    return nullptr;
  }

  // TODO
  auto ret = op->IsSupport(primitive, in_tensors, out_tensors);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NPU op is not supported.";
    delete op;
    return nullptr;
  }
  ret = op->Init(primitive, in_tensors, out_tensors);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NPU op init failed.";
    delete op;
    return nullptr;
  }
  return op;
}
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_