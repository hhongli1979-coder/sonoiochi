#include "src/expression/net.h"
#include "src/expression/import.h"
#include "src/expression/ops.h"

using namespace mindspore::lite;

int main(int argc, char **argv) {
    Import import;
    auto net = import.ImportMs(argv[1]);
    net->PrintDot();
    net->MakeMs("mobile_export.ms");
 // delete net
 #if 1   
    auto inputM = NN::Input({8, 224, 224, 3});
    auto labelM = NN::Input({100});
    auto label = labelM->create("label");
    auto input = inputM->create("input");
    auto loss_fn = NN::SoftmaxCrossEntropy();
    auto optimizer = NN::Adam(0.2);
    auto train = net->TrainNet(optimizer,loss_fn,{input,label});
    train->MakeMs("mobile_export_train.ms");
    train->PrintDot();
    delete train;
#endif
}