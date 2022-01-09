/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "src/expression/node.h"
#include "src/expression/ops.h"
#include "src/expression/export.h"
#include "src/runtime/infer_manager.h"
#include "src/common/utils.h"
namespace mindspore {
namespace lite {

int Node::name_id;

std::vector<EXPR *> Node::construct(const std::vector<EXPR *> &inputs) {
  if (inputs.size() >= expr()->params().size()) {
    expr()->set_params(inputs);
  } else {
    for (std::size_t i = 0; i < inputs.size(); i++) {
      expr()->set_params(i, inputs[i]);
    }
  }
  InferShape();
  std::vector<EXPR *> res = {expr()};
  return res;
}

int Node::CreateTensorFromExpr(const std::vector<EXPR *> &expr, std::vector<Tensor*> *tensors) {
  MS_ASSERT(tensors != nullptr);
  int ret = RET_OK;
  for (auto e : expr) {
    // Tensor -> TensorC
    auto type = (e->node()->primitive() != schema::PrimitiveType_NONE) ? Category::VAR : Category::CONST_TENSOR;
    auto t = std::make_unique<Tensor>(e->data_type(), e->dims(), (mindspore::Format)e->format(), type);
    if (t == nullptr) {
      ret = RET_NULL_PTR;
      break;
    }
    // copy data if any
    if (type == Category::CONST_TENSOR) {
      void *dst = t->MutableData();
      if (dst == nullptr) {
      ret = RET_NULL_PTR;
      break;
      }
      if (e->node()->data() && e->node()->data()->data().size()) {
        uint8_t *src = e->node()->data()->data().data();
        memcpy(dst, src, t->Size());
      }
    }
    tensors->push_back(t.release());
  }
  return ret;
}

void Node::FreeAllTensors(std::vector<Tensor *> *tensors) {
  MS_ASSERT(tensors != nullptr);
  for (auto &t : *tensors) {
      delete t;
  }
  tensors->clear();
}

int Node::InferShape() {
  auto ret = RET_OK;
  std::vector<Tensor *> in_tensors;
  std::vector<Tensor *> out_tensors;
  // build in \ out tensors
  ret = CreateTensorFromExpr(expr()->params(), &in_tensors);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Failed in create in tensors";
    FreeAllTensors(&in_tensors);
    return RET_ERROR;
  }
  std::vector<EXPR *> expr;
  for (auto &e : expr_) {
    expr.push_back(&e);
  }
  ret = CreateTensorFromExpr(expr, &out_tensors);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Failed in create out tensors";
    FreeAllTensors(&in_tensors);
    FreeAllTensors(&out_tensors);
    return RET_ERROR;
  }
  // Do infer Shape
  ret = KernelInferShape(in_tensors, out_tensors, OpParam());
  std::cout << "kernel " << name_ << ": " << ret << std::endl;
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "failed in infer shape for " << name();
    FreeAllTensors(&in_tensors);
    FreeAllTensors(&out_tensors);
    return RET_ERROR;
  }
  // copy infer shape into expr
  for (uint32_t i = 0; i < expr_.size(); i++) {
    auto e = &expr_.at(i);
    auto o = out_tensors.at(i);
    e->set_format((o->format()));
    e->set_data_type(o->data_type());
    e->SetDims(o->shape());
    std::cout << "\toutput " << i << "dim:" << e->dims() << " size=" << e->dims().size() << std::endl;
  }
  // cleanup
  FreeAllTensors(&in_tensors);
  FreeAllTensors(&out_tensors);

  return ret;
}

Node *Node::CreateWeights(int index, std::vector<int> dims, TypeId data_type, int format, std::string name) {
  auto weights = NN::Input(dims);
  weights->set_name(this->name() + "/" + name);
  int size = std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>());
  weights->data()->SetSize(size);
  expr()->set_params(index, weights->expr());
  return weights;
}

Node *Node::CreateConstTensor(int index, std::vector<int> dims, TypeId data_type, int format, std::string name,
                              const void *data) {
  auto tensor = NN::Input(dims, data_type, format);
  int elem_size = DataTypeSize(data_type);
  tensor->set_name(this->name() + "/" + name);
  int size = std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()) * elem_size;
  tensor->data()->SetSize(size);
  tensor->data()->Copy(reinterpret_cast<const uint8_t *>(data), size);
  expr()->set_params(index, tensor->expr());
  return tensor;
}

void Node::RenameWeights(std::string name) {
  for (auto &in : inputs()) {
    if (in != nullptr) {
      Node *node = in->node();
      if (node != nullptr) {
        if (node->name()[0] == '/') {
          node->set_name(name + node->name());
        }
      }
    }
  }
}

Node::~Node() {}

}  // namespace lite
}  // namespace mindspore
