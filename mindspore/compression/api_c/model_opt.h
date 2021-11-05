//
// Created by hgq on 2021/11/5.
//

#ifndef LITE_MODEL_OPT_H
#define LITE_MODEL_OPT_H
class ModelOpt : public Model {
  int Train(arg...) {
    OnTrainBegin();
    super.Train(arg..., callbacks);
    OnTrainEnd();
  }
};
#endif //LITE_MODEL_OPT_H
