#include "Lenet.hpp"

int main(int argc, char *argv[]) {
  auto net = new Lenet("Lenet");
  auto inputM = NN::Input({3, 32, 32});
  VARP *input = inputM->create();
  std::vector<VARP *> in = {input};
  auto x = net->construct(in);
  x[0]->print();
  return 0;
}