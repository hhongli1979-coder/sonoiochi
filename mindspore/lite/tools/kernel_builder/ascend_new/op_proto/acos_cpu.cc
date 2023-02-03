#include "acos_cpu.h"
namespace ge {

IMPLEMT_COMMON_INFERFUNC(AcosCpuInferShape)
{
    return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(AcosCpu, AcosCpuVerify)
{
    return GRAPH_SUCCESS;
}

COMMON_INFER_FUNC_REG(AcosCpu, AcosCpuInferShape);
VERIFY_FUNC_REG(AcosCpu, AcosCpuVerify);

}  // namespace ge
