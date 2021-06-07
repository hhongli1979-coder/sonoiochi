#include "minddata/dataset/audio/kernels/data_utils.h"
#include <opencv2/imgproc/types_c.h>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <utility>
#include <opencv2/imgcodecs.hpp>
#include "utils/ms_utils.h"

<<<<<<< HEAD
#include "minddata/dataset/include/constants.h"
=======
#include "minddata/dataset/include/dataset//ut/pythonconstants.h"
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/util/random.h"

namespace mindspore {
namespace dataset {

<<<<<<< HEAD
=======
//double Sqrt(double a, double b){
//  double r =a*a + b*b;
//  double l =0;
//  double mid;
//  if(r == 1){ return 1; }
//  do{
//    mid =(r + l)/2;
//    if(mid*mid > a*a + b*b){
//	    r = mid;
//    }
//    else{
//	    l = mid;
//    }
//   }while((mid*mid - a*a - b*b) < -1e-10 || (mid*mid - a*a - b*b) > 1e-10);
//  return mid;
//}
//
//double Arctan(double a, double b){
//  //第一个输入为虚部，第二个输入为实部
//  double x;//泰勒分子
//  int y;//泰勒分母
//  double phase = 0;
////  if(b = 0){ return ((y > 0)? phase - x/y: phase + x/y); }
////  else{}
//  if(b/a < 1 && b/a>0){
//      x = b/a;
//      y = 1;
//	  for(int j = 1;x/y >1e-10;j++){
//	     phase = ((j % 2 == 0)? phase - x/y: phase + x/y);
//	     x *= b/a * b/a;
//	     y += 2;
//	  }
//	  return phase;
//  }
////  else{
//  if(b/a>1){
//      x = a/b;
//	  y = 1;
//	  for(int j = 1;x/y >1e-10;j++){
//	     phase = ((j % 2 == 0)? phase - x/y: phase + x/y);
//	     x *= a/b * a/b;
//	     y += 2;
//	  }
//	  return (M_PI/2 - phase);
//  }
//  if(b/a==1) return M_PI/4;
//  if(b/a<0) return -Arctan(a, -b);
//  return 0;
//}
//
//double Atan2(double b, double a){
//  if(a * b > 0 && a > 0) return Arctan(a, b);
//  if(a * b > 0 && a < 0) return Arctan(a, b)-M_PI;
//  if(a * b < 0 && a > 0) return Arctan(a, b);
//  if(a * b < 0 && a < 0) return Arctan(a, b)+M_PI;
//  if(a * b == 0 && b > 0) return M_PI/2;
//  if(a * b == 0 && b < 0) return -M_PI/2;
//  if(a * b == 0 && a > 0) return 0;
//  if(a * b == 0 && a < 0) return M_PI;
//  if(a == 0 && b == 0) return 0;
//  return 0;
//}
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6

Status MagphaseFunction(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, float power) {
  try {
    double a;
    double b;

    TensorShape out_shape = input->shape();
    std::shared_ptr<Tensor> output_tensor;
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(out_shape, input->type(), &output_tensor));

    for(int i = 0;i < input->shape()[0];i++){
<<<<<<< HEAD
        RETURN_IF_NOT_OK(input->GetItemAt<double>(&a, {i, 0}));
        RETURN_IF_NOT_OK(input->GetItemAt<double>(&b, {i, 1}));

	    output_tensor->SetItemAt({i,0}, std::pow(a*a + b*b, 0.5*power));
		output_tensor->SetItemAt({i,1}, std::atan2(b, a));
    }
    *output = std::static_pointer_cast<Tensor>(output_tensor);
=======
        RETURN_IF_NOT_OK(input->GetItemAt<double>(&a, {i, 0}));//实
        RETURN_IF_NOT_OK(input->GetItemAt<double>(&b, {i, 1}));//虚
//        std::cout << "input中第" << i+1 << "个复数" << a << "+" << b << "i" << std::endl;
//        //求mag
//	    output_tensor->SetItemAt({i,0}, Sqrt(a, b));
//	    //phase
//		output_tensor->SetItemAt({i,1}, Atan2(b, a));
		//求mag
	    output_tensor->SetItemAt({i,0}, std::pow(a*a + b*b, 0.5*power));
	    //phase
		output_tensor->SetItemAt({i,1}, std::atan2(b, a));
    }
    // 将结果赋值给输出
    *output = std::static_pointer_cast<Tensor>(output_tensor);
    // 返回一个正常的状态码
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    return Status::OK();
  } catch (const cv::Exception &e) {
    RETURN_STATUS_UNEXPECTED("Magphase: " + std::string(e.what()));
  }
}

}  // namespace dataset
}  // namespace mindspore
