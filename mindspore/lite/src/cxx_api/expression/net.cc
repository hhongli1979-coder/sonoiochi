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

#include "include/api/net.h"
#include "include/api/status.h"
#include "src/cxx_api/expression/net_impl.h"
#include "src/cxx_api/expression/node_impl.h"
#include "src/expression/ops.h"

namespace mindspore {

std::vector<Expr *> Node::operator()(const std::vector<Expr *> &inputs) {
  auto in = Expr::convert(inputs);
  auto out = impl_->node_->construct(in);
  return Expr::convert(out);
}

Expr *Node::Create(std::string name) {
  auto expr = impl_->node_->create(name);
  return reinterpret_cast<Expr *>(expr);
}

Net::Net(std::string name) {
  auto net = new (std::nothrow) Net_Impl(this);
  if (net == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate network implementation";
    return;
    auto netl = new lite::Net(name);
    if (net == nullptr) {
      MS_LOG(ERROR) << "Cannot allocate network lite";
      return;
    }
    net->net_ = netl;
  }
}

Net::Net() : Net("") {}

std::vector<Expr *> Net::construct(const std::vector<Expr *> &inputs) {
  auto in = Expr::convert(inputs);
  auto out = impl_->net_->construct(in);
  return Expr::convert(out);
}

std::vector<Expr *> Net::add(const std::vector<Expr *> &inputs) {
  auto in = Expr::convert(inputs);
  auto out = impl_->net_->add(in);
  return Expr::convert(out);
}

std::vector<Expr *> Net::operator()(const std::vector<Expr *> &inputs) {
  auto in = Expr::convert(inputs);
  auto x = construct(inputs);
  impl_->net_->input_ = in;
  auto out = Expr::convert(x);
  impl_->net_->output_ = out;
  impl_->net_->real_output_ = out;
  return x;
}

void Net::Register(Net *net, std::string &&name) {
  auto net_lite = net->impl_->net_;
  impl_->net_->Register(net_lite, std::move(name));
}

void Net::Register(Node *node, std::string &&name) {
  auto node_lite = node->impl_->node();
  impl_->net_->Register(node_lite, std::move(name));
}

std::shared_ptr<NodeSet> Net::trainable_params() {
  auto node_set = std::make_shared<NodeSet>();
  node_set->set_ = impl_->net_->trainable_params();
  return node_set;
}

void Net::Add(Node *node) {
  auto node_lite = node->impl_->node();
  impl_->net_->Add(node_lite);
}

void Net::Add(Net *net) {
  auto net_lite = net->impl_->net_;
  impl_->net_->Add(net_lite);
}

int Net::MakeMs(std::string file_name) {
  auto graph = impl_->net_->MakeMs(file_name);
  if (graph == nullptr) {
    MS_LOG(ERROR) << "cannot create ms file" << file_name;
  }
  return kSuccess;
}

Net *Net::TrainNet(Node *optimizer, Node *loss_fn, std::vector<Expr *> inputs) {
  auto opt = optimizer->impl_->node();
  auto loss = loss_fn->impl_->node();
  auto in = Expr::convert(inputs);
  auto ret_net = impl_->net_->TrainNet(opt, loss, in);
  if (ret_net == nullptr) {
    MS_LOG(ERROR) << "failed to train network";
    return nullptr;
  }
  return this;
}

namespace NN {
Net *Sequential() {
  auto net = new Net();
  auto impl = new Net_Impl(net);
  return impl->Sequential();
}
}  // namespace NN
}  // namespace mindspore