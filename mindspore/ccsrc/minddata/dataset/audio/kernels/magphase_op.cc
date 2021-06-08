#include "minddata/dataset/audio/kernels/magphase_op.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"


namespace mindspore {
namespace dataset {

const float MagphaseOp::kPower = 1.0;


Status MagphaseOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output)
{
    IO_CHECK(input, output);
    CHECK_FAIL_RETURN_UNEXPECTED(input->shape().Size() == 2, "Magphase: input shape is not (H, W).");
    CHECK_FAIL_RETURN_UNEXPECTED(input->shape()[1] == 2, "Magphase: input shape is not (..., 2).");
    CHECK_FAIL_RETURN_UNEXPECTED(input->type() == DataType::DE_FLOAT64 ||
                                 input->type() == DataType::DE_FLOAT32 ||
                                 input->type() == DataType::DE_FLOAT16
                                 , "Magphase: input type is not float or double.");

    Status rc = MagphaseFunction(input, output, power_);
    RETURN_IF_NOT_OK(rc);

    return Status::OK();
}


} // namespace dataset
} // namespace mindspore

