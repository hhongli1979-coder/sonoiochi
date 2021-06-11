#include "minddata/dataset/audio/kernels/data_utils.h"
namespace mindspore {
namespace dataset {
Status CreateDctOp(std::shared_ptr<Tensor> *output, int n_mfcc, int n_mels, std::string norm) {
  float temp = 0;
  std::shared_ptr<Tensor> dct;
  std::vector<float> trans;
  TensorShape dct_shape({n_mels, n_mfcc});
  for (int b = 0; b < n_mels; b++) {
    for (int a = 0; a < n_mfcc; a++) {
      temp = PI / n_mels * (b + 0.5) * a;
      temp = cos(temp);
      if (norm == "None") {
        temp *= 2.0;
      } else {
        assert(norm == "ortho");
        if (a == 0.0) {
          temp *= 1.0 / sqrt(2.0);
        }
        temp *= sqrt(2.0 / n_mels);
      }

      trans.push_back(temp);
    }
  }
  Tensor::CreateFromVector(trans, dct_shape, &dct);
  *output = dct;
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore