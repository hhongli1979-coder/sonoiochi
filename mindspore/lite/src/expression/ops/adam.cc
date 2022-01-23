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

#include "src/expression/ops/adam.h"
#include <memory>
#include "src/expression/ops.h"
#include "src/expression/ops/assign.h"
#include "nnacl/fp32_grad/optimizer.h"

namespace mindspore {
namespace lite {

std::vector<EXPR *> AdamM::Clone(EXPR* grad, EXPR* weight) {
  auto adam = new AdamM();
  adam->CloneOpParam<AdamParameter>(OpParam());
  adam->set_name(UniqueName(name()));
  adam->set_primitive(primitive());
  adam->expr()->SetSize(10);
  // setup weight and momentum
  adam->expr()->set_params(0, weight);
  auto dims = grad->dims();
  auto m = adam->CreateWeights(1, dims, kNumberTypeFloat32, KHWC, "m");
  auto m_data = m->data();
  m_data->Fill(Param::ZEROS);

  auto v = adam->CreateWeights(2, dims, kNumberTypeFloat32, KHWC, "v");
  auto v_data = v->data();
  v_data->Fill(Param::ZEROS);

  // copy parameters
  for (int i = 3; i < 9; i++) {
    adam->expr()->set_params(i, this->input(i));
  }
  adam->expr()->set_params(9, grad);
  return (*adam)(adam->inputs());
}

AdamM::AdamM(float learning_rate, float beta1, float beta2, float eps,
             bool use_nesterov, float weight_decay, float loss_scale) {
  auto op_param = reinterpret_cast<AdamParameter*>(malloc(sizeof(AdamParameter)));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ActivationParameter";
    return;
  }
  memset(op_param, 0, sizeof(AdamParameter));
  op_param->use_nesterov_ = use_nesterov;
  SetOpParam(op_param);
  set_primitive(schema::PrimitiveType_Adam);

  // Adam Network
  expr()->SetSize(10);
  auto assign1 = new AssignM(0);
  PushOp(assign1);
  auto assign2 = new AssignM(0);
  PushOp(assign2);
  auto mul1 = NN::Mul();
  PushOp(mul1);
  auto mul2 = NN::Mul();
  PushOp(mul2);
  auto tmp = 1.0f;
  mul1->CreateConstTensor(0, {1}, kNumberTypeFloat32, KHWC, "beta1-power", &tmp);
  mul1->CreateConstTensor(1, {1}, kNumberTypeFloat32, KHWC, "beta1-data", &beta1);
  auto o1 = (*mul1)({});
  assign1_ = (*assign1)({mul1->input(0), o1.front()}).front();
  mul2->CreateConstTensor(0, {1}, kNumberTypeFloat32, KHWC, "beta1-power", &tmp);
  mul2->CreateConstTensor(1, {1}, kNumberTypeFloat32, KHWC, "beta1-data", &beta2);
  auto o2 = (*mul2)({});
  assign2_ = (*assign2)({mul2->input(0),o2.front()}).front();
  expr()->set_params(3, o1.front());
  expr()->set_params(4, o2.front());
  CreateConstTensor(5, {1}, kNumberTypeFloat32, KHWC, "learning-rate", &learning_rate);
  CreateConstTensor(6, {1}, kNumberTypeFloat32, KHWC, "beta1", &beta1);
  CreateConstTensor(7, {1}, kNumberTypeFloat32, KHWC, "beta2", &beta2);
  CreateConstTensor(8, {1}, kNumberTypeFloat32, KHWC, "epsilon", &eps);
  // grad 9
  set_name("Adam");
}

int AdamM::UnPopulate(const std::unique_ptr<schema::CNodeT> &cnode) {
  auto param = reinterpret_cast<const AdamParameter *>(OpParam());
  auto prim = new schema::AdamT;
  prim->use_nesterov = param->use_nesterov_;
  prim->use_locking = false;
  cnode->primitive->value.value = prim;
  return RET_OK;
}

namespace NN {
Node *Adam(float learning_rate, float beta1, float beta2, float eps,
           bool use_nesterov, float weight_decay, float loss_scale) {
  if (!(weight_decay >= 0.0f && weight_decay <= 0.0f)) {
    MS_LOG_ERROR << "Weight decay is not supported";
    return nullptr;
  }

  if (!(loss_scale >= 1.0f && loss_scale <= 1.0f)) {
    MS_LOG_ERROR << "Loss scale is not supported";
    return nullptr;
  }

  auto a = new AdamM(learning_rate, beta1, beta2, eps, use_nesterov, weight_decay, loss_scale);
  return a;
}
}  // namespace NN

}  // namespace lite
}  // namespace mindspore

