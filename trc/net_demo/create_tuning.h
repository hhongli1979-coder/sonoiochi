#ifndef CREATE_TUNING_H_
#define CREATE_TUNING_H_

namespace mindspore::lite {
class Model;
}

mindspore::lite::Model* CreateTuning(int feature_dim, int num_classes, int batch_size);

#endif  // CREATE_TUNING_H_
