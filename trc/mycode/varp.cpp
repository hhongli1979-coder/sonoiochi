#include "varp.hpp"
#include <iostream>
#include "node.hpp"


void VARP::Print(VARP *v) {
  if (v->visited) return;
  v->visited = true;
  for (auto itr : v->params_) {
    std::cout << "\"" << itr->node_->name() << "\"->" << "\"" 
    << v->node_->name() << "\"" << std::endl;
    Print(itr);
  }
}

void VARP::printDot() {
  // std::unordered_map<std::string> lables;
  std::cout << "digraph \"expr\" { " << std::endl;
  Print(this);
  std::cout << "}" << std::endl;
}
