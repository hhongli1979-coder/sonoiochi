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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_NET_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_NET_H_
#include "src/expression/node.h"
#include <stack>
#include "src/expression/ops.h"
#include "inner/model_generated.h"

namespace mindspore {
namespace lite {

#define REG(_name)                                                              \
  _name->set_name(this->name().empty() ? #_name : this->name() + "/" + #_name); \
  PushOp(_name);                                                                \
  _name->RenameOps(_name->name())

class ExportSession;

class Net : public Node {
 public:
  Net() = default;
  Net(std::string name) : Node(name) {}
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override;
  std::vector<EXPR *> operator()(const std::vector<EXPR *> &inputs) override {
    auto x = construct(inputs);
    output_ = x;
    return x;
  }
  void RenameOps(std::string name) override;
  std::unique_ptr<Net> TrainNet(Node *optimizer, Node *loss_fn, std::vector<EXPR *> inputs) { return nullptr; }
  void PrintDot() { EXPR::PrintDot(output_); }
  void PushOp(Node *n) { ops_.push_back(n); }
  void PushOutput(EXPR *e) { output_.push_back(e); }
  void PushInput(EXPR *e) { input_.push_back(e); }
  std::set<Node *> FindLearnable() override;
  ExportSession *session() { return session_; }
  std::vector<Node *> Sort();
  int BuildGrad(Node *optimizer);
  int BuildGrad(Node *optimizer, std::set<Node *> learnable);
  mindspore::schema::MetaGraphT *MakeMs();
  schema::MetaGraph *meta_graph() { return meta_graph_; }
  std::vector<EXPR *> add(const std::vector<EXPR *> &input) {
    auto _add = NN::Add();
    _add->set_name(name() + "/add-" + std::to_string(idx));
    idx++;
    ops_.push_back(_add);
    return (*_add)(input);
  }
  virtual ~Net();

 private:
  std::vector<Node *> ops_;
  std::map<EXPR *, std::list<EXPR *>> outmap_;  // outputs per expression
  std::map<EXPR *, std::list<EXPR *>> inmap_;   // inputs per expression
  std::vector<EXPR *> output_;                  // network output expression
  std::vector<EXPR *> input_;                   // network input expression
  int idx = 0;
  schema::MetaGraph *meta_graph_;
  ExportSession *session_;
  void TopoSortUtil(EXPR *v, std::stack<EXPR *> &stack);
};

}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_NET_H_