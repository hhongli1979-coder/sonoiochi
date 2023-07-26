#include <Eigen/Core>

void div_elemwise(Eigen::MatrixXd &A, Eigen::MatrixXd &B, Eigen::MatrixXd &C) {
  // 检查输入维度是否相同
  if (A.rows() != B.rows() || A.cols() != B.cols() || A.rows() != C.rows() || A.cols() != C.cols()) {
    throw std::runtime_error("Input tensor shapes must be the same");
  }

  // 计算element-wise除法
  C = A.array() / B.array();
}
