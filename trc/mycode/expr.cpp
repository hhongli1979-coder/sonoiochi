#include "expr.hpp"
#include <iostream>
#include "node.hpp"

 int EXPR::id_idx_ = 0;

std::string EXPR::name() {
  return node_->name();
}

void EXPR::Travers(EXPR *e, std::function<void(EXPR *e, EXPR *itr)> cb) {
  if (e->visited) return;
  e->visited = true;
  for (auto &itr : e->params_) {
    cb(e, itr);
    Travers(itr, cb);
  }
  }

void EXPR::Clear(EXPR *e) {
  e->visited = false;
  for (auto &itr : e->params_) Clear(itr);
}

void EXPR::printDot() {
  // std::unordered_map<std::string> lables;
  std::cout << "digraph \"expr\" { " << std::endl;
  Travers(this, [](EXPR *e, EXPR *itr) {
    std::cout << "\"" << itr->node_->name() << "\"->"
              << "\"" << e->node_->name() << "\"" << std::endl;
  });
  std::cout << "}" << std::endl;
  Clear(this);
}
