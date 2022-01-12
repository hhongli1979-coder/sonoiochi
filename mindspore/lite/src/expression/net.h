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
#include "inner/model_generated.h"

namespace mindspore {
namespace lite {

#define REG(_name)  Register(_name,#_name)                                                            \

class ExportSession;

class Net : public Node {
 public:
  Net() = default;
  Net(std::string name) : Node(name) {}
  
  
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override;
  std::vector<EXPR *> operator()(const std::vector<EXPR *> &inputs) override {
    input_ = inputs;
    auto x = construct(inputs);
    output_ = x;
    return x;
  }
  void update_name(std::string name) override;
  std::unique_ptr<Net> TrainNet(Node *optimizer, Node *loss_fn, std::vector<EXPR *> inputs);
  void PrintDot() { EXPR::PrintDot(output_); }
  void PushOp(Node *n) { ops_.push_back(n); }
  void PushOutput(EXPR *e) { output_.push_back(e); }
  void PushInput(EXPR *e) { input_.push_back(e); }
  std::set<Node *> FindLearnable() override;
  ExportSession *session() { return session_; }
  std::vector<Node *> Sort();
  int BuildGrad(Node *optimizer);
  int BuildGrad(Node *optimizer, std::set<Node *> learnable);

  
  std::unique_ptr<schema::MetaGraphT> MakeMs();
  std::unique_ptr<schema::MetaGraphT> MakeMs(std::string file_name);
  schema::MetaGraph *meta_graph() { return meta_graph_; }
  int Save(const schema::MetaGraphT& graph, std::string filename);
  virtual ~Net();
  protected:
  std::vector<EXPR *> add(const std::vector<EXPR *> &input);
  void Register(Node *node, std::string &&name) {
    if (node != nullptr) {
     PushOp(node);
     node->update_name(name);
  }
  }
  std::vector<Node *> ops_;
  private:
  std::map<EXPR *, std::list<EXPR *>> outmap_;  // outputs per expression
  std::map<EXPR *, std::list<EXPR *>> inmap_;   // inputs per expression
  std::vector<EXPR *> output_;                  // network output expression
  std::vector<EXPR *> input_;                   // network input expression
  schema::MetaGraph *meta_graph_;
  ExportSession *session_;
  void TopoSortUtil(EXPR *v, std::stack<EXPR *> &stack);
};


class NetWithLoss: public Net {
  public:
  NetWithLoss(Net *net, Node *loss): net_(net), loss_(loss) {
    REG(net_);
    REG(loss_);
   };
  std::vector <EXPR *> construct (const std::vector<EXPR *> &inputs) {
    auto input = inputs[0];
    auto label = inputs[1];
    auto x = (*net_)({input});
    x = (*loss_)({x[0],label});
    return x;
  }
  private:
  Net *net_;
  Node *loss_;
};


}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_NET_H_