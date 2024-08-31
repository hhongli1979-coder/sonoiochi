//
// Created by jojo on 24-8-28.
//

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_REFACTOR_ADD_OP_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_REFACTOR_ADD_OP_H_

#include "ir/refactor/ms_tensor.h"

namespace mindspore {
namespace kernel {
namespace ascend {
mindspore::tensor::MsTensor AddCall(const tensor::MsTensor &self, const tensor::MsTensor &other);
}
}
}

#endif //MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_REFACTOR_ADD_OP_H_
