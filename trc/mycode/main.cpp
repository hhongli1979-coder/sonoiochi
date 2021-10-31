#include "Lenet.hpp"
#include "export.hpp"

int main(int argc, char *argv[]) {
  auto net = new Lenet("Lenet");
  auto inputM = NN::Input({3, 32, 32});
  EXPR *input = inputM->create("input");
  std::vector<EXPR *> in = {input};
  auto x = net->construct(in);
  EXPR::printDot(x);

  Export ex(EXPR::ItemCount());
  ex.MakeMs(x); 
  return 0;
}