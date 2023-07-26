#include <Eigen/Dense>
using namespace Eigen;

void add_elemwise(Eigen::MatrixXd &A, Eigen::MatrixXd &B, Eigen::MatrixXd &C) {
  // 检查输入维度是否相同
  if (A.rows() != B.rows() || A.cols() != B.cols() || A.rows() != C.rows() || A.cols() != C.cols()) {
    throw runtime_error("Input tensor shapes must be the same");
  }

  // 使用Eigen库提供的"+"运算符进行element-wise加法操作
  C = A + B;
}
