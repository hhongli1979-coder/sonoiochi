#include <iostream>

#include "ir/func_graph.h"
#include "session/cpu_session.h"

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

  std::cout << "CPUSession==========" << std::endl;
  auto session = std::make_shared<mindspore::session::CPUSession>();
  session->Init(0);
  std::cout << "==================" << std::endl;

  return 0;
}