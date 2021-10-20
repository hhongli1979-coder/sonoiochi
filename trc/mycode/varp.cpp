#include "varp.hpp"
#include <iostream>
#include "module.hpp"

void VARP::print(int level) {
  for (int i = 0; i < level; i++) std::cout << "-";
  std::cout << modins_->name() << std::endl;
  for (auto itr : params_) {
    itr->print(level + 1);
  }
}