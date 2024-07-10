#include "acme/include/op_creator.h"
#include "acme/src/ops/host_src/matmul_op.h"
#include "acme/src/ops/host_src/add_op.h"
#include "acme/src/ops/host_src/cast_op.h"

#define CREATE_FUNC_WITH_PARAM(op_name, PARAM_CLASS)                                                                  \
  AcmeOpPtr Create##op_name##Op(const InputsImmutableInfoList &inputs_ii, const OutputsImmutableInfoList &outputs_ii, \
                                const PARAM_CLASS &param) {                                                           \
    return std::make_shared<op_name##Op>(inputs_ii, outputs_ii, param);                                               \
  }

#define CREATE_FUNC_WITHOUT_PARAM(op_name)                                    \
  AcmeOpPtr Create##op_name##Op(const InputsImmutableInfoList &inputs_ii,     \
                                const OutputsImmutableInfoList &outputs_ii) { \
    return std::make_shared<op_name##Op>(inputs_ii, outputs_ii);              \
  }

namespace mindspore {
namespace acme {
CREATE_FUNC_WITH_PARAM(Matmul, MatmulParam)
CREATE_FUNC_WITHOUT_PARAM(Add)
CREATE_FUNC_WITHOUT_PARAM(Cast)
}  // namespace acme
}  // namespace mindspore