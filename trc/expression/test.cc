#include "src/expression/net.h"
#include "src/expression/import.h"
#include "src/expression/ops.h"

using namespace mindspore::lite;

int main(int argc, char **argv) {
  std::string model_name = "mobilenetv2";
  std::string fb_path = "";
  int opt;
  while ((opt = getopt(argc, argv, "m:f:")) != -1) {
    switch (opt) {
      case 'm':
        model_name = std::string(optarg);
      break;
      case 'f':
        fb_path = std::string(optarg);
      break;
    }
  }
  Import import;
  auto net = import.ImportMs(fb_path);
  if (net == nullptr) {
    std::cout << " import failed " << std::endl;
  }
  std::unique_ptr<Node> inputM;
  std::unique_ptr<Node> labelM;
  if (model_name == "mobilenetv2") {
    const int batch = 32;
    inputM = std::unique_ptr<Node>(NN::Input({batch, 224, 224, 3}));
    labelM = std::unique_ptr<Node>(NN::Input({batch, 10}));
  } else if (model_name == "lenet") {
    const int batch = 32;
    inputM = std::unique_ptr<Node>(NN::Input({batch, 32, 32, 1}));
    labelM = std::unique_ptr<Node>(NN::Input({batch, 10}));
  } else {
    std::cout << "model name " << model_name << "is not valid" << std::endl;
    return -1;
  }
  EXPR *label = labelM->create("label");
  EXPR *input = inputM->create("input");
 #if 1
    auto loss_fn = NN::SoftmaxCrossEntropy();
    mindspore::AdamConfig cfg;
    cfg.beta1_ = 0.9;
    cfg.beta2_ = 0.999;
    cfg.eps_= 1e-8;
    cfg.learning_rate_ = 1e-2;
    auto optimizer = NN::Adam(net->trainable_params(), cfg);
    auto train = net->TrainNet(optimizer,loss_fn,{input,label});
    if (train == nullptr) {
        std::cout << "failed to run network";
        return -1;
    }
    std::cout  << "Building train model..." << std::endl;
    train->MakeMs(model_name + "_export_train.ms");
    delete train;
    return 0;
#endif
}