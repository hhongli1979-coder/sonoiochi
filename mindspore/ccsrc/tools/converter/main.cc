#include <iostream>

#include "ir/func_graph.h"
#include "include/inference.h"
#include "utils/context/ms_context.h"

int main() {
  auto funcGraph = std::make_shared<mindspore::FuncGraph>();
  std::cout << "Converter" << std::endl;
  std::cout << "FuncGraph==========" << std::endl;
  if (funcGraph != nullptr) {
    auto p = funcGraph->add_parameter();
    if (p == nullptr) {
      std::cout << "add_parameter return nullptr" << std::endl;
      return 0;
    }
    p->set_name("123");
    std::cout << p->name() << std::endl;
    funcGraph->dump();
    std::cout << "==================" << std::endl;
  } else {
    std::cout << "Graph is nullptr" << std::endl;
  }
  return 0;
}