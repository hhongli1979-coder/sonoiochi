#include "Lenet.h"
#include "mobilenetv2.h"
#include "src/expression/export.h"
#include "src/expression/import.h"

std::vector<EXPR *> ForwardExpression(Net *net, std::vector<EXPR *> input) {
  auto x = (*net)(input);
  return x;
}

std::unique_ptr<Net> CreateTrainNet(Net *net, std::vector<EXPR *> inputs) {
  auto loss_fn = NN::SoftmaxCrossEntropy();
  AdamConfig cfg;
  auto optimizer = NN::Adam(net->trainable_params(),cfg);
  auto netTrain = net->TrainNet(optimizer, loss_fn, inputs);
  return std::unique_ptr<Net>(netTrain);
}

#if 0
int main(int argc, char *argv[]) {
  /*
  std::unique_ptr<Net> net;
  if (argc > 1) {
    net = CreateNet(argv[1]);
  }
  if (net == nullptr) {
    std::cout << "Did not create network" << std::endl;
  } else {
  net->PrintDot();
  }
  */
  auto inputM = std::unique_ptr<Node>(NN::Input({1, 32, 32, 3}));
  auto labelM = std::unique_ptr<Node>(NN::Input({10}));
  EXPR *label = labelM->create("label");
  EXPR *input = inputM->create("input");
  if (argc == 1) {
    auto net = std::make_unique<Lenet>("Lenet");
    auto x = ForwardExpression(net.get(), {input});
    net->PrintDot();
    #if 0
    auto ms_graph = net->MakeMs();
    std::vector<EXPR *> inputs = {input, label};
    auto netTrain = CreateTrainNet(net.get(), inputs);
    if (netTrain != nullptr) netTrain->PrintDot();
    #endif
  } else {
    auto netloss = new ImportWithLoss(argv[1]);
    auto x = (*netloss)({input, label});
    // netloss->PrintDot();
    auto optimizer = NN::Adam(0.2); 
    // netloss->BuildGrad(optimizer);
    // netloss->BuildGrad(optimizer,netloss->small_->FindLearnable());
    netloss->PrintDot(); 
    delete netloss;
  }
  return 0;
}
#else
#endif
