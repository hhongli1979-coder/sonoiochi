#include "expr.hpp"
#include <iostream>
#include "node.hpp"

int EXPR::id_idx_ = 0;

std::string EXPR::name() { return node_->name(); }

void EXPR::Travers(std::function<void(EXPR *e, EXPR *itr)> cb) {
  if (!visited) {
    visited = true;
    for (auto &itr : params_) {
      cb(this, itr);
      itr->Travers(cb);
    }
  }
}

void EXPR::Clear() {
  visited = false;
  for (auto &itr : params_) itr->Clear();
}

void EXPR::printDot(std::vector<EXPR *> vec) {
  // std::unordered_map<std::string> lables;
  std::cout << "digraph \"expr\" { " << std::endl;
  for (auto e : vec) {
    e->Travers([](EXPR *e, EXPR *itr) {
      std::cout << "\"" << itr->node_->name() << "\"->"
                << "\"" << e->node_->name() << "\"" << std::endl;
    });
  }
  std::cout << "}" << std::endl;
  for (auto e : vec) e->Clear();
}
