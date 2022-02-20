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

#include "src/cxx_api/expression/net_impl.h"
#include <vector>
#include "src/expression/import.h"
#include "src/expression/ops.h"

namespace mindspore {

Sequential::Sequential() {
  auto impl = NetImpl::GetImpl(this);
  impl->Sequential();
}

lite::Node *Sequential::GetNode(NetBase *element) {
  lite::Node *lite_node;
  switch (element->type()) {
    case kNodeType: {
      Node *node = reinterpret_cast<Node *>(element);
      auto impl = NodeImpl::GetImpl(node);
      lite_node = impl->node();
      break;
    }
    case kNetType: {
      auto net = reinterpret_cast<Net *>(element);
      auto impl = NetImpl::GetImpl(net);
      lite_node = impl->net();
      break;
    }
  }
  return lite_node;
}

void Sequential::Add(NetBase *element) {
  lite::Node *node = GetNode(element);
  auto impl = NetImpl::GetImpl(this);
  impl->net()->Add(node);
}

NetWithLoss::NetWithLoss(Net *net, Node *loss) : net_(net), loss_fn_(loss) {
  REG(net_);
  Register(loss_fn_, "_loss_fn");
}

std::vector<Expr *> NetWithLoss::construct(const std::vector<Expr *> &inputs) {
  auto input = inputs[0];
  auto label = inputs[1];
  auto x = (*net_)({input});
  x = (*loss_fn_)({x[0], label});
  return x;
}

NetImpl::~NetImpl() { delete net_; }

NetImpl::NetImpl(Net *p) { pnet_ = p; }

NetImpl::NetImpl(Graph *g) { pnet_ = g->net_.get(); }

std::vector<lite::EXPR *> NetImpl::construct(const std::vector<lite::EXPR *> &inputs) {
  auto in = Expr::convert(inputs);
  auto out = pnet_->construct(in);
  return Expr::convert(out);
}

void NetImpl::Sequential() {
  auto net = lite::NN::Sequential();
  if (net == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate sequential net";
    return;
  }
  set_net(net);
}

Status NetImpl::Import(schema::MetaGraph *mg) {
  lite::Import import;
  net_ = import.ImportMs(mg);
  if (net_ == nullptr) {
    MS_LOG(ERROR) << "Fail to set NetImpl lite::Net";
    return kLiteNullptr;
  }
  return kSuccess;
}

Status NetImpl::TrainNet(Node *optimizer, const std::vector<Expr *> &inputs) {
  auto impl = NodeImpl::GetImpl(optimizer);
  auto opt = impl->node();
  auto in = Expr::convert(inputs);
  auto ret_net = net()->TrainNet(opt, in);
  if (ret_net == nullptr) {
    MS_LOG(ERROR) << "failed to train network";
    return kLiteNullptr;
  }
  return kSuccess;
}

namespace NN {
Net *Sequential() {
  auto net = new mindspore::Sequential();
  if (net == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate ";
    return nullptr;
  }
  return net;
}

Net *NetWithLoss(Net *net, Node *loss) {
  auto loss_net = new mindspore::NetWithLoss(net, loss);
  if (net == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate loss net";
    return nullptr;
  }
  return loss_net;
}

}  // namespace NN

}  // namespace mindspore
