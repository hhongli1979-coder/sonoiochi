#include "Lenet.h"
#include "src/expression/export.h"


std::vector<EXPR *> ForwardExpression(Node *net, std::vector<EXPR *> input) {
  
  auto x = (*net)(input);
  return x;
}


std::unique_ptr<Node> CreateTrainNet(Node *net, std::vector<EXPR *> inputs) {
 auto loss_fn = NN::SoftmaxCrossEntropy();
 auto optimizer = NN::Adam(net->params(),0.2);
 auto netTrain = net->TrainNet(optimizer,loss_fn,inputs);
 return netTrain;
}


int main(int argc, char *argv[]) {
  
  auto inputM = std::unique_ptr<Node>(NN::Input({1, 32, 32, 3}));
  auto labelM = std::unique_ptr<Node>(NN::Input({10}));
  EXPR *input = inputM->create("input");
  auto net =  std::make_unique<Lenet>("Lenet");
  auto x = ForwardExpression(net.get(),{input});
  net->PrintDot();
  auto ms_graph = net->MakeMs();
  
  EXPR *label = labelM->create("label");
  std::vector<EXPR *> inputs = {input,label};
  auto netTrain = CreateTrainNet(net.get(),inputs);
  if (netTrain != nullptr)
    netTrain->PrintDot();
  return 0;
}