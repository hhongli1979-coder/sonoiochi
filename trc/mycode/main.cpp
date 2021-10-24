#include "Lenet.hpp"

int main(int argc, char *argv[]) {
  auto net = new Lenet("Lenet");
  auto inputM = NN::Input({3, 32, 32});
  VARP *input = inputM->create("input");
  std::vector<VARP *> in = {input};
  auto x = net->forward(in);
  x[0]->printDot();
  return 0;
}