#include "src/expression/net.h"
#include "src/expression/import.h"
#include "src/expression/ops.h"

using namespace mindspore::lite;

int main(int argc, char **argv) {
    Import import;
    auto net = import.ImportMs(argv[1]);
    if (net == nullptr) {
        std::cout << " import failed " << std::endl;
    }
 //   net->MakeMs("mobile_export.ms");
 // delete net
 #if 1   
    auto inputM = NN::Input({32, 224, 224, 3});
    auto labelM = NN::Input({32, 10});
    auto label = labelM->create("label");
    auto input = inputM->create("input");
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
    train->MakeMs("mobile_export_train.ms");
    delete train;
    return 0;
#endif
}