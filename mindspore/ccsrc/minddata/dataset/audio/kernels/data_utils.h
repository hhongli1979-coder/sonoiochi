#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_IMAGE_UTILS_H_

//#include <setjmp.h>

#include <memory>
#include <random>
#include <string>
#include <vector>
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {

Status MagphaseFunction(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, float power);

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_