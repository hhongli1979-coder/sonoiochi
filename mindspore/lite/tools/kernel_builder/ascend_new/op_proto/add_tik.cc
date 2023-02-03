#include "add_tik.h"
namespace ge {

IMPLEMT_COMMON_INFERFUNC(AddTikInferShape)
{
    return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(AddTik, AddTikVerify)
{
    return GRAPH_SUCCESS;
}

COMMON_INFER_FUNC_REG(AddTik, AddTikInferShape);
VERIFY_FUNC_REG(AddTik, AddTikVerify);

}  // namespace ge
