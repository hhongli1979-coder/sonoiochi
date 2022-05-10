/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_CoreML_OP_CoreML_OP_
#define MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_CoreML_OP_CoreML_OP_
#include <utility>
#include <vector>
#include <string>
#include <set>
#include <unordered_map>
#include "proto/Model.pb.h"
#include "proto/NeuralNetwork.pb.h"
#include "schema/model_generated.h"
#include "include/errorcode.h"
#include "include/api/types.h"
#include "include/api/data_type.h"
#include "src/common/log_adapter.h"
#include "src/common/log_util.h"
#include "nnacl/op_base.h"
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NOT_SUPPORT;
using mindspore::lite::RET_OK;
namespace mindspore {
class CoreMLOp {
 public:
  CoreMLOp(const schema::Primitive *primitive, std::vector<mindspore::MSTensor> in_tensors,
        std::vector<mindspore::MSTensor> out_tensors, std::string name)
      : op_primitive_(primitive),
        in_tensors_(std::move(in_tensors)),
        out_tensors_(std::move(out_tensors)),
        name_(std::move(name)) {
    if (primitive != nullptr) {
      type_ = primitive->value_type();
    }
  }

  // the op will be managed by ml_model, no need to manually release
  virtual ~CoreMLOp() = default;

  virtual int IsSupport() { return RET_ERROR; }

  virtual int Init() {
    op_ = new (std::nothrow) CoreML::Specification::NeuralNetworkLayer();
    if (op_ == nullptr) {
      MS_LOG(ERROR) << "New CoreML op " << name_ << " failed.";
      return RET_ERROR;
    }
    op_->set_name("CoreML_" + name_);
    SetCoreMLOpInOut();
    return RET_OK;
  }

  virtual CoreML::Specification::NeuralNetworkLayer *BuildLayer() { return nullptr; };

  void set_inputs(const std::vector<mindspore::MSTensor> &in_tensors) { this->in_tensors_ = in_tensors; }

  void set_input(const mindspore::MSTensor& in_tensor, int index) {
    MS_ASSERT(static_cast<size_t>(index) < in_tensors_.size());
    this->in_tensors_[index] = in_tensor;
  }

  void set_outputs(const std::vector<mindspore::MSTensor> &out_tensors) { this->out_tensors_ = out_tensors; }

  const std::vector<mindspore::MSTensor> &inputs() { return this->in_tensors_; }

  const std::vector<mindspore::MSTensor> &outputs() { return this->out_tensors_; }

  void set_in_ops(const std::vector<CoreMLOp *> &in_ops) { this->in_ops_ = in_ops; }

  void set_out_ops(const std::vector<CoreMLOp *> &out_ops) { this->out_ops_ = out_ops; }

  const std::vector<CoreMLOp *> &in_ops() const { return this->in_ops_; }

  const std::vector<CoreMLOp *> &out_ops() const { return this->out_ops_; }

  schema::PrimitiveType type() const { return type_; }

  std::string name() const { return this->name_; }

  void set_name(const std::string &name) { this->name_ = name; }

 protected:
  // override this method if the op has tensor which does not need to add to graph，e.g.，const tensor.
  virtual void SetCoreMLOpInOut() {
    MS_ASSERT(op_ != nullptr);
    for (const auto &in_tensor : in_tensors_) {
      op_->add_input(in_tensor.Name());
    }
    for (const auto &out_tensor : out_tensors_) {
      op_->add_output(out_tensor.Name());
    }
  }

  const schema::Primitive *op_primitive_ = nullptr;
  std::vector<mindspore::MSTensor> in_tensors_;
  std::vector<mindspore::MSTensor> out_tensors_;
  std::vector<CoreMLOp *> in_ops_;
  std::vector<CoreMLOp *> out_ops_;
  schema::PrimitiveType type_ = schema::PrimitiveType_NONE;
  std::string name_;
  CoreML::Specification::NeuralNetworkLayer* op_ = nullptr;
};

typedef CoreMLOp *(*CoreMLGetOp)(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                           const std::vector<mindspore::MSTensor> &out_tensors, const std::string& name);

template <class T>
CoreMLOp *GetCoreMLOp(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                const std::vector<mindspore::MSTensor> &out_tensors, const std::string& name) {
  auto shape = out_tensors.front().Shape();
  if (std::find(shape.begin(), shape.end(), -1) != shape.end()) {
    MS_LOG(ERROR) << "CoreML does not support runtime inference shape.";
    return nullptr;
  }
  auto *op = new (std::nothrow) T(primitive, in_tensors, out_tensors, name);
  if (op == nullptr) {
    MS_LOG(ERROR) << "op is nullptr.";
    return nullptr;
  }
  auto ret = op->IsSupport();
  if (ret != RET_OK) {
    MS_LOG(WARNING) << "CoreML op is not supported.";
    delete op;
    return nullptr;
  }
  ret = op->Init();
  if (ret != RET_OK) {
    MS_LOG(WARNING) << "NPU op init failed.";
    delete op;
    return nullptr;
  }
  return op;
}
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_CoreML_OP_CoreML_OP_
