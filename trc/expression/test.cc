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
    auto inputM = NN::Input({8, 224, 224, 3});
    auto labelM = NN::Input({80});
    auto label = labelM->create("label");
    auto input = inputM->create("input");
    auto loss_fn = NN::SoftmaxCrossEntropy();
    AdamConfig cfg;
    auto optimizer = NN::Adam(net->trainable_params(), cfg);
    auto train = net->TrainNet(optimizer,loss_fn,{input,label});
    train->MakeMs("mobile_export_train.ms");
    delete train;
#endif
}