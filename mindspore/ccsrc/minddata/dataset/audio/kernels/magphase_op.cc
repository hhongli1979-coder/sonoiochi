<<<<<<< HEAD
#include "minddata/dataset/audio/kernels/magphase_op.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"


=======
// 引入声明算子类的头文件
#include "minddata/dataset/audio/kernels/magphase_op.h"
//test
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"

// 定义命名空间 mindspore::dataset
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
namespace mindspore {
namespace dataset {

const float MagphaseOp::kPower = 1.0;

<<<<<<< HEAD

=======
// 实现算子类的 Compute 函数
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
Status MagphaseOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output)
{
    IO_CHECK(input, output);
    CHECK_FAIL_RETURN_UNEXPECTED(input->shape().Size() == 2, "Magphase: input shape is not (H, W).");
    CHECK_FAIL_RETURN_UNEXPECTED(input->shape()[1] == 2, "Magphase: input shape is not (..., 2).");
    CHECK_FAIL_RETURN_UNEXPECTED(input->type() == DataType::DE_FLOAT64 ||
                                 input->type() == DataType::DE_FLOAT32 ||
                                 input->type() == DataType::DE_FLOAT16
                                 , "Magphase: input type is not float or double.");
<<<<<<< HEAD
=======
//    if(input->type() != DataType::DE_FLOAT16 && input->type() != DataType::DE_FLOAT32 && input->type() != DataType::DE_FLOAT64){
//            std::string err_msg ="input.type is error,expected input.type is float , double ";
//            MS_LOG(ERROR) << err_msg;
//            RETURN_STATUS_SYNTAX_ERROR(err_msg);
//    }
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6

    Status rc = MagphaseFunction(input, output, power_);
    RETURN_IF_NOT_OK(rc);

    return Status::OK();
}

<<<<<<< HEAD
=======
// 涉及到输出形状的变化，如 Resize 会改变输出图像 Tensor 的长、宽，则需要重载此函数
//Status MagphaseOp::OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs)
//{
// 根据输入 TensorShape 计算输出 TensorShape
//}

// 涉及到输出数据类型的变化，如 Decode 会改变输出图像的数据类型，则需要重载此函数
//Status MagphaseOp::OutputType(const std::vector<DataType> &inputs, std::vector<DataType> &outputs)
//{
// 根据输入 DataType 计算输出 DataType
//}

>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
} // namespace dataset
} // namespace mindspore

