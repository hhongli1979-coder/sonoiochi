#include <Eigen/Dense>
#include <iostream>

using Eigen::MatrixXd;

void sub_elemwise(Eigen::MatrixXd &A, Eigen::MatrixXd &B, Eigen::MatrixXd &C) {
  // 检查输入维度是否相同
  if (A.rows() != B.rows() || A.cols() != B.cols() || A.rows() != C.rows() || A.cols() != C.cols()) {
    throw std::runtime_error("Input matrix dimensions must be the same");
  }

  // 进行element-wise减法运算
  C = A - B;
}
