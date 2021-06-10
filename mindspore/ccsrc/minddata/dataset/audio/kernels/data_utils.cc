#include "minddata/dataset/audio/kernels/data_utils.h"
#include <opencv2/imgproc/types_c.h>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <utility>
#include <opencv2/imgcodecs.hpp>
#include "utils/ms_utils.h"

#include "minddata/dataset/include/dataset/constants.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/util/random.h"

namespace mindspore {
namespace dataset {



Status MagphaseFunction(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, float power) {
  try {
    double a;
    double b;

    TensorShape out_shape = input->shape();
    std::shared_ptr<Tensor> output_tensor;
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(out_shape, input->type(), &output_tensor));

    for(int i = 0;i < input->shape()[0];i++){
        RETURN_IF_NOT_OK(input->GetItemAt<double>(&a, {i, 0}));
        RETURN_IF_NOT_OK(input->GetItemAt<double>(&b, {i, 1}));

	    output_tensor->SetItemAt({i,0}, std::pow(a*a + b*b, 0.5*power));

		output_tensor->SetItemAt({i,1}, std::atan2(b, a));
    }

    *output = std::static_pointer_cast<Tensor>(output_tensor);

    return Status::OK();
  } catch (const cv::Exception &e) {
    RETURN_STATUS_UNEXPECTED("Magphase: " + std::string(e.what()));
  }
}

}  // namespace dataset
}  // namespace mindspore
