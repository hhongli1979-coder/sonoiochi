<<<<<<< HEAD
#include "common/common.h"
#include "common/cvop_common.h"
#include "minddata/dataset/audio/kernels/magphase_op.h"
#include "minddata/dataset/kernels/tensor_op.h"
=======

#include "common/common.h"
#include "common/cvop_common.h"
#include "minddata/dataset/audio/kernels/magphase_op.h"
// TensorOp 基类的定义
#include "minddata/dataset/kernels/tensor_op.h"
//test
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"
#include "utils/log_adapter.h"

#include <vector>
#include <iostream>

using namespace mindspore::dataset;
using mindspore::MsLogLevel::INFO;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;

class MindDataTestMagphaseOp : public UT::Common {
  protected:
    MindDataTestMagphaseOp() {}
};

<<<<<<< HEAD

TEST_F(MindDataTestMagphaseOp, Test0) {
  MS_LOG(INFO) << "Doing TestMagphaseOpPass.";
  std::unique_ptr<MagphaseOp> op(new MagphaseOp());
  std::vector<double> test_vector={3,4};
  std::vector<double> t(2);
=======
// 用例名称 TestMagphaseOp 可根据用例测试的具体内容来标注
TEST_F(MindDataTestMagphaseOp, Test0) {
  MS_LOG(INFO) << "Doing TestMagphaseOpPass.";
  // 默认参数
  std::unique_ptr<MagphaseOp> op(new MagphaseOp());
  std::vector<double> test_vector={3,4};
  std::vector<double> t(2);
//  TensorShape shape=({1,2});
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  std::shared_ptr<Tensor> input_tensor;
  std::shared_ptr<Tensor> output_tensor;
  Tensor::CreateFromVector(test_vector,TensorShape({1,(long int)test_vector.size()}),&input_tensor);
  Status st =op->Compute(input_tensor,&output_tensor);
  output_tensor->GetItemAt(&t[0],{0,0});
  output_tensor->GetItemAt(&t[1],{0,1});
  std::cout << "mag:" << t[0] << "  phase:" << t[1] << std::endl;
  EXPECT_TRUE(st.IsOk());

  MS_LOG(INFO) << "TestMagphaseOpPass end.";
}

TEST_F(MindDataTestMagphaseOp, Test1) {
  MS_LOG(INFO) << "Doing Test2.";
<<<<<<< HEAD
=======
  // power=2.0
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  float power=2.0;
  std::unique_ptr<MagphaseOp> op(new MagphaseOp(power));
  std::shared_ptr<Tensor> input_tensor;
  std::shared_ptr<Tensor> output_tensor;
  std::vector<double> t(8);
  std::vector<double> test_vector={3,4,-3,4,3,-4,-3,-4};

  Tensor::CreateFromVector(test_vector,TensorShape({4,2}),&input_tensor);
  Status st  =op->Compute(input_tensor,&output_tensor);
  for(int i=0;i<output_tensor->shape()[0];i++){
      output_tensor->GetItemAt(&t[2*i],{i,0});
      output_tensor->GetItemAt(&t[2*i + 1],{i,1});
      std::cout << "mag:" << t[2*i] << "  phase:" << t[2*i + 1] << std::endl;
  }
  EXPECT_TRUE(st.IsOk());
  MS_LOG(INFO) << "Test2 end.";
}

TEST_F(MindDataTestMagphaseOp, Test2) {
  MS_LOG(INFO) << "Doing Test3.";
<<<<<<< HEAD
=======
  // 创建算子，执行相关功能
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  float power=1.0;
  std::unique_ptr<MagphaseOp> op(new MagphaseOp(power));
  std::shared_ptr<Tensor> input_tensor;
  std::shared_ptr<Tensor> output_tensor;
  std::vector<double> t(8);
  std::vector<double> test_vector={500,4,-5,400,0.0005,-4,-5,-0.0004};

  Tensor::CreateFromVector(test_vector,TensorShape({4,2}),&input_tensor);
  Status st  =op->Compute(input_tensor,&output_tensor);
  for(int i=0;i<output_tensor->shape()[0];i++){
      output_tensor->GetItemAt(&t[2*i],{i,0});
      output_tensor->GetItemAt(&t[2*i + 1],{i,1});
      std::cout << "mag:" << t[2*i] << "  phase:" << t[2*i + 1] << std::endl;
  }
  EXPECT_TRUE(st.IsOk());
  MS_LOG(INFO) << "Test3 end.";
}

TEST_F(MindDataTestMagphaseOp, TestFail) {
  MS_LOG(INFO) << "Doing TestFail.";
<<<<<<< HEAD
=======
  // 输入shape不正确，报错
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  std::unique_ptr<MagphaseOp> op(new MagphaseOp());
  std::shared_ptr<Tensor> input_tensor;
  std::shared_ptr<Tensor> output_tensor;
  std::vector<double> t(8);
  std::vector<double> test_vector={5,4,-5,4,5,-4,-5,-4};

  Tensor::CreateFromVector(test_vector,TensorShape({2,2,2}),&input_tensor);
  Status st  =op->Compute(input_tensor,&output_tensor);
  for(int i=0;i<output_tensor->shape()[0];i++){
      output_tensor->GetItemAt(&t[2*i],{i,0});
      output_tensor->GetItemAt(&t[2*i + 1],{i,1});
      std::cout << "mag:" << t[2*i] << "  phase:" << t[2*i + 1] << std::endl;
  }
  EXPECT_TRUE(st.IsOk());
  MS_LOG(INFO) << "TestFail end.";
}

