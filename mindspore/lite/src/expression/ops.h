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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_

#include "src/expression/cfg.h"
#include "src/expression/net.h"
#include "inner/model_generated.h"
#include <vector>

namespace mindspore {
namespace lite {
class BatchNorm2dM : public Node {
 public:
  BatchNorm2dM(int outp, float momentum, float epsilon);
  std::vector<EXPR *> Grad(EXPR *expr) override;
};

class BatchNorm2dGradM : public Node {
 public:
  explicit BatchNorm2dGradM(BatchNorm2dM &bn_node);
};



class InputM : public Node {
 public:
  InputM(const std::vector<int> dims, TypeId data_type, int fmt);
  Param *data() override {return &data_;}
 private:
  Param data_;
};

class ConvM : public Node {
 public:
  ConvM() = delete;
  explicit ConvM(OpParameter *param) {
    SetOpParam(param);
    Init();
  }
  explicit ConvM(const ConvConfig &cfg);
  void LoadTensors(const std::vector<const schema::Tensor *> value_tensors) override;
  Param *weight() override { return input(1)->node()->data(); }
  std::vector<EXPR *> Grad(EXPR *expr) override;

 private:
  void Init() {
    expr()->SetSize(2);
    set_primitive(schema::PrimitiveType_Conv2DFusion);
    set_name(UniqueName("Conv"));
    CreateWeight();
  }
  void CreateWeight();
};

class ConvInputGradM : public Node {
 public:
  explicit ConvInputGradM(ConvM &conv_node);
};

class ConvFilterGradM : public Node {
 public:
  explicit ConvFilterGradM(ConvM &conv_node);
};

class ReduceM: public Node {
  public:
  ReduceM(schema::ReduceMode mode, bool keep_dims, const std::vector<int> &axis);
  Param *weight() override { return input(1)->node()->data(); }
};

class ActM : public Node {
 public:
  ActM(): ActM(schema::ActivationType_NO_ACTIVATION) {}
  ActM(schema::ActivationType type);
  schema::ActivationType type_;
  std::vector<EXPR *> Grad(EXPR *expr) override;
};

class DenseM : public Node {
 public:
  DenseM() = delete;
  DenseM(OpParameter *param) {
    SetOpParam(param);
    Init();
  }
  DenseM(int in, int out, bool has_bias);
  Param *weight() override { return input(1)->node()->data(); }
  std::vector<EXPR *> Grad(EXPR *expr) override;
 private:
  void Init() {
    expr()->SetSize(2);
    set_primitive(schema::PrimitiveType_MatMul);
    CreateWeights();
  }
  void CreateWeights();
};

class SoftmaxCrossEntropyM : public Node {
 public:
  SoftmaxCrossEntropyM() {
    expr()->SetSize(2);
    set_primitive(schema::PrimitiveType_SoftmaxCrossEntropyWithLogits);
  }
  // EXPR *Grad(int index, EXPR *expr) override;
};

class ReshapeM : public Node {
 public:
  explicit ReshapeM(const std::vector<int> &shape);
  explicit ReshapeM(OpParameter *param);
};

class MaxPoolM : public Node {
 public:
  MaxPoolM() {
    set_primitive(schema::PrimitiveType_MaxPoolFusion);
  }
};

class TransposeM : public Node {
 public:
  TransposeM() {
    set_primitive(schema::PrimitiveType_Transpose);
  }
};

class BiasAddM : public Node {
 public:
  BiasAddM() {
    set_primitive(schema::PrimitiveType_BiasAdd);
  }
};

class AddM : public Node {
 public:
  AddM();
  std::vector<EXPR *> Grad(EXPR *expr) override;
};


class AdamM: public Node {
  public:
  AdamM(float lr) : lr_(lr) {
    set_primitive(schema::PrimitiveType_Adam);
    set_name("Adam");
  }
  Node *Clone() override;
  private:
  float lr_;  
};

class DependM: public Node {
  public:
   DependM() : Node(UniqueName("depend")) {}
};


namespace NN {
Node *Conv2D(const ConvConfig &cfg);
Node *Relu();
Node *Dense(int in, int out, bool has_bias = false);
Node *Input(const std::vector<int> dims, TypeId data_type = kNumberTypeFloat32, int fmt = NHWC);
Node *Add();
Node *SoftmaxCrossEntropy();
Net *Sequential();
Node *Adam(float lr);
Node *Depend();

// TODO
Node *Softmax();
Node *BatchNorm2D(int outp, float momentum = 0.9, float epsilon = 1e-5f);
Node *Sigmoid();
Node *DropOut();
Node *ReLU6();
Node *Reshape(const std::vector<int> &shape);
Node *ReduceMean(bool keep_dims, const std::vector<int> &dims);
Node *ReduceSum(bool keep_dims, const std::vector<int> &dims);

};  // namespace NN

}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
