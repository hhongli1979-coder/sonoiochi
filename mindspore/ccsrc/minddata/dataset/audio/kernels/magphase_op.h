<<<<<<< HEAD
=======
// 宏定义，与文件路径保持一致
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_MAGPHASE_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_MAGPHASE_OP_H_

#include <memory>
#include <vector>
#include <string>

<<<<<<< HEAD
#include "minddata/dataset/kernels/tensor_op.h"
=======
// TensorOp 基类的定义
#include "minddata/dataset/kernels/tensor_op.h"
//test
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"

<<<<<<< HEAD

namespace mindspore {
namespace dataset {


class MagphaseOp : public TensorOp {
 public:
  static const float kPower;
=======
// 定义命名空间mindspore::dataset
namespace mindspore {
namespace dataset {

// 算子类继承 TensorOp 基类
class MagphaseOp : public TensorOp {
 public:
  static const float kPower;
  // 算子的构造函数，入参跟控制算子功能的参数相关
  //MagphaseOp(arg1, arg2, arg3);
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  explicit MagphaseOp(float power =  kPower)
      : power_(power) {}

  ~MagphaseOp() override = default;
<<<<<<< HEAD
  Status Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) override;
  std::string Name() const override { return kMagphaseOp; }

=======
  // （必选）根据算子输入个数，选取其下一种方式声明 Compute 函数：
  // 1.当输入为单个 Tensor 时，重写此 Compute
  Status Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) override;
  // 2.当输入为多个 Tensor 时，重写此 Compute
  //  Status Compute(const TensorRow &input, TensorRow *output) override;
  // （必选）声明函数 Name，用作表示当前函数的名称
  std::string Name() const override { return kMagphaseOp; }
//  std::string Name() override;
  // （可选）声明函数 OutputType，在算子会改变输出数据类型时需要重写
  //  Status OutputType(const std::vector<DataType> &inputs, std::vector<DataType> &outputs) override;
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
 protected:
  float power_;
};

}// namespace dataset
}// namespace mindspore
#endif// MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_MAGPHASE_OP_H_