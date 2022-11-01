#include <stdio.h>
#include <stdbool.h>
#include "mindapi_c/ir/func_graph.h"
#include "mindapi_c/ir/anf.h"
#include "mindapi_c/ir/value.h"
#include "mindapi_c/ir/primitive.h"
#include "mindapi_c/ir/context.h"
#include "mindapi_c/base/status.h"

int main(int argc, char *argv[]) {
  ResMgrHandle res_mgr = MSResourceManagerCreate();
  GraphHandle fg = MSFuncGraphCreate(res_mgr);
  ParameterHandle x = MSFuncGraphAddParameter(res_mgr, fg);

  STATUS ret = MSParameterSetName(x, "input");
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }

  char str_buf[10];
  ret = MSParameterGetName(x, str_buf, 10);
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }
  printf("%s\n", str_buf, 10);

  PrimitiveHandle add = MSPrimitive(res_mgr, "add");
  ValueNodeHandle value_node_1 = MSValueNode(res_mgr, add);

  ValueHandle value = MSMakeValueInt64(res_mgr, 1);
  ValueNodeHandle value_node_2 = MSValueNode(res_mgr, value);

  AnfNodeHandle nodes[] = {value_node_1, x, value_node_2};
  CNodeHandle cnode = MSFuncGraphNewCNode(res_mgr, fg, nodes, 3);
  ret = MSFuncGraphSetOutput(fg, cnode, false);
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }

  AnfNodeHandle out_node = MSFuncGraphGetOutput(res_mgr, fg);
  AnfNodeHandle cnode_1 = MSCNodeGetInput(res_mgr, out_node, 1);
  char str_buf_1[10];
  ret = MSParameterGetName(cnode_1, str_buf_1, 10);
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }
  printf("%s\n", str_buf_1, 10);

  MSResourceManagerDestroy(res_mgr);
  printf("Call C_API success!");
  return 0;
}