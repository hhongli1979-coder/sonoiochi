#include "mobilenetv2.h"
#include "Lenet.h"

#include "src/expression/export.h"
#include "src/expression/import.h"
#include "src/expression/ops.h"


#if 0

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
  int opt;
  Net *net = nullptr;
  std::string model_name = "mobilenetv2";
  while ((opt = getopt(argc, argv, "m:")) != -1) {
    switch (opt) {
      case 'm':
        model_name = std::string(optarg);
    }
  }
  std::unique_ptr<Node> inputM;
  std::unique_ptr<Node> labelM;
  if (model_name == "mobilenetv2") {
    const int batch = 32;
    inputM = std::unique_ptr<Node>(NN::Input({batch, 224, 224, 3}));
    labelM = std::unique_ptr<Node>(NN::Input({batch, 10}));
    net = MobileNetV2();
  } else if (model_name == "lenet") {
    const int batch = 32;
    inputM = std::unique_ptr<Node>(NN::Input({batch, 32, 32, 1}));
    labelM = std::unique_ptr<Node>(NN::Input({batch, 10}));
    net = new Lenet5();
  } else {
    std::cout << "model name " << model_name << "is not valid" << std::endl;
    return -1;
  }
  EXPR *label = labelM->create("label");
  EXPR *input = inputM->create("input");
  auto loss = NN::SoftmaxCrossEntropy();
  auto x = (*net)({input});  // ask Yoni ???
  net->MakeMs(model_name + "_infer.ms");

  mindspore::AdamConfig cfg;
  cfg.beta1_ = 0.9;
  cfg.beta2_ = 0.999;
  cfg.eps_ = 1e-8;
  cfg.learning_rate_ = 1e-2;
  auto optimizer = NN::Adam(net->trainable_params(), cfg);
  auto trained = net->TrainNet(optimizer, loss, {input, label});
  trained->MakeMs(model_name + "_train.ms");
  // auto res = net->Save(*graph, model_name + ".ms");
  delete trained;
}
#endif
