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
  auto optimizer = NN::Adam(0.2);
  auto netTrain = net->TrainNet(optimizer, loss_fn, inputs);
  return netTrain;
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
int main(int argc, char *argv[]) {
  auto inputM = std::unique_ptr<Node>(NN::Input({16, 224, 224, 3}));
  auto labelM = std::unique_ptr<Node>(NN::Input({100}));
  EXPR *label = labelM->create("label");
  EXPR *input = inputM->create("input");
  auto optimizer = NN::Adam(0.2);
  auto loss = NN::SoftmaxCrossEntropy();
  Net *mnv2 = MobileNetV2();
  auto x = (*mnv2)({input});
  // mnv2->PrintDot();
  // auto trained = mnv2->TrainNet(optimizer, loss, {input,label});
  mnv2->PrintDot();
  auto graph = mnv2->MakeMs();
  auto res = mnv2->Save(*graph,"mnv2.ms");
  if (res != RET_OK) std::cout << "cannot save file" << std::endl;
  delete mnv2;
}
#endif