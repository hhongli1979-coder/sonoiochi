#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_MAGPHASE_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_MAGPHASE_OP_H_

#include <memory>
#include <vector>
#include <string>

#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"


namespace mindspore {
namespace dataset {

class MagphaseOp : public TensorOp {
 public:
  static const float kPower;

  explicit MagphaseOp(float power =  kPower)
      : power_(power) {}

  ~MagphaseOp() override = default;

  Status Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) override;

  std::string Name() const override { return kMagphaseOp; }

 protected:
  float power_;
};

}// namespace dataset
}// namespace mindspore
#endif// MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_MAGPHASE_OP_H_