#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
REG_OP(AttentionQKVFusion)
  .INPUT(x1, TensorType({DT_FLOAT16}))
  .INPUT(x2, TensorType({DT_FLOAT16}))
  .INPUT(bias, TensorType({DT_FLOAT16}))
  .OUTPUT(y, TensorType({DT_FLOAT16}))
  .ATTR(transpose_a, Bool, false)
  .ATTR(transpose_b, Bool, false)
  .OP_END_FACTORY_REG(AttentionQKVFusion)
}