#include "add_dsl.h"
namespace ge {

IMPLEMT_COMMON_INFERFUNC(AddDSLInferShape)
{
    return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(AddDSL, AddDSLVerify)
{
    return GRAPH_SUCCESS;
}

COMMON_INFER_FUNC_REG(AddDSL, AddDSLInferShape);
VERIFY_FUNC_REG(AddDSL, AddDSLVerify);

}  // namespace ge
