#include "expr.hpp"
#include <iostream>
#include "node.hpp"


void EXPR::Print(EXPR *e) {
  if (e->visited) return;
  e->visited = true;
  for (auto itr : e->params_) {
    std::cout << "\"" << itr->node_->name() << "\"->" << "\"" 
    << e->node_->name() << "\"" << std::endl;
    Print(itr);
  }
  Clear(e);
}


void EXPR::Clear(EXPR *e) {
  e->visited = false;
  for (auto &itr: e->params_)
  Clear(itr);
}



void EXPR::printDot() {
  // std::unordered_map<std::string> lables;
  std::cout << "digraph \"expr\" { " << std::endl;
  Print(this);
  std::cout << "}" << std::endl;
}
