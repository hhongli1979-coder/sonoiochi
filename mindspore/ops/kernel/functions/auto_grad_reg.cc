//
// Created by jojo on 24-11-18.
//

#include "mindspore/ops/kernel/functions/auto_grad_reg.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
TransposeAutoGradReg &TransposeAutoGradReg::Get() {
  static TransposeAutoGradReg reg;
  return reg;
}

AddmmAutoGradReg &AddmmAutoGradReg::Get() {
  static AddmmAutoGradReg reg;
  return reg;
}

ReshapeAutoGradReg &ReshapeAutoGradReg::Get() {
  static ReshapeAutoGradReg reg;
  return reg;
}

ViewAutoGradReg &ViewAutoGradReg::Get() {
  static ViewAutoGradReg reg;
  return reg;
}

MatMulExtAutoGradReg &MatMulExtAutoGradReg::Get() {
  static MatMulExtAutoGradReg reg;
  return reg;
}

AddAutoGradReg &AddAutoGradReg::Get() {
  static AddAutoGradReg reg;
  return reg;
}

ContiguousAutoGradReg &ContiguousAutoGradReg::Get() {
  static ContiguousAutoGradReg reg;
  return reg;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
