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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_EXPR_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_EXPR_H_

#include <vector>
#include <list>
#include <memory>
#include <functional>

namespace mindspore {
namespace lite {

class Node;

class EXPR {
 public:
  EXPR() {
    id_ = id_idx_;
    id_idx_++;
  }
  static void PrintDot(std::vector<EXPR *> vec);
  static void Replace(std::vector<EXPR *> vec, std::vector<EXPR *> old, std::vector<EXPR *> n);
  // static void Delete(std::vector<EXPR *> vec);
  void Travers(std::function<bool(EXPR *e, EXPR *itr)> cb);
  int id() { return id_; }
  std::string name();
  std::vector<EXPR *> params_;
  static int ItemCount() { return id_idx_; }
  void set_node(Node *node) { node_ = node; }
  Node *node() { return node_; }

 private:
  void Replace(EXPR *&old, EXPR *&n, std::vector<Node *> &to_delete);
  // void Delete(std::list<EXPR *> &to_delete);
  static int id_idx_;
  Node *node_;
  int id_;
  bool visited = false;
  void Clear();
};
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_EXPR_H_
