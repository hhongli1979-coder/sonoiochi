#include <Eigen/Dense>
#include <iostream>

using Eigen::MatrixXd;

void mul_matmul(Eigen::MatrixXd &A, Eigen::MatrixXd &B, Eigen::MatrixXd &C) {
  // 检查输入维度是否匹配
  if (A.cols() != B.rows() || A.rows() != C.rows() || B.cols() != C.cols()) {
    throw std::runtime_error("Input matrix dimensions must match");
  }

  // 进行矩阵乘法运算
  C = A * B;
}
