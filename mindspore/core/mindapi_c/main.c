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

  // test basic func graph building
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

  // test get func graph in out
  size_t input_num_1 = MSFuncGraphGetInputsNum(res_mgr, fg, &ret);
  printf("input num 1: %ld\n", input_num_1);
  AnfNodeHandle *input_nodes_1 = (AnfNodeHandle *)malloc(sizeof(AnfNodeHandle) * input_num_1);
  ret = MSFuncGraphGetInputs(res_mgr, fg, input_nodes_1);
  ret = MSParameterGetName(input_nodes_1[0], str_buf, 10);
  printf("%s\n", str_buf, 10);

  AnfNodeHandle out_node = MSFuncGraphGetOutput(res_mgr, fg);
  AnfNodeHandle cnode_1 = MSCNodeGetInput(res_mgr, out_node, 1);
  ret = MSParameterGetName(cnode_1, str_buf, 10);
  printf("%s\n", str_buf, 10);

  // size_t input_num_2 = MSCNodeGetInputsNum(res_mgr, cnode_1);
  // printf("input num 2: %ld\n", input_num_2);
  // AnfNodeHandle *input_nodes_2 = (AnfNodeHandle *)malloc(sizeof(AnfNodeHandle) * input_num_2);
  // ret = MSFCNodeGetInputs(res_mgr, fg, input_nodes_1);
  // ret = MSParameterGetName(input_nodes_2[1], str_buf, 10);
  // printf("%s\n", str_buf, 10);

  // // test get & set abstract
  // AbstractBaseHandle abs = MSParameterGetAbstract(res_mgr, input_nodes_2[1]);
  // ret = MSParameterSetAbstract(input_nodes_2[1], abs);
  // if (ret != RET_OK) {
  //   MSResourceManagerDestroy(res_mgr);
  //   return 1;
  // }

  // test graph change
  ParameterHandle y = MSFuncGraphAddParameter(res_mgr, fg);
  ret = MSParameterSetName(y, "lyj_test");
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }

  ret = MSFuncGraphReplace(fg, x, y);
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }

  // test make and get value
  ValueNodeHandle vfp1 = MSMakeValueFloat32(res_mgr, 1.2);
  ValueNodeHandle vfp2 = MSMakeValueFloat32(res_mgr, 3.14);
  ValueNodeHandle vfp3 = MSMakeValueFloat32(res_mgr, 9.8);
  ValueNodeHandle values[] = {vfp1, vfp2, vfp3};
  ValueHandle tuple = MSMakeValueTuple(res_mgr, values, 3);

  printf("Got Int64 :%d , Ret: %d \n", MSGetValueInt64(value, &ret), ret);

  ValueNodeHandle v_str = MSMakeValueString(res_mgr, "Great!");
  char str_buff100[100];
  ret = MSGetValueString(v_str, str_buff100, 20);
  printf("Got String :%s , Ret: %d \n", str_buff100, ret);

  size_t tuple_size = MSGetValueTuplenNum(tuple);
  ValueHandle *value_tuple_node = (ValueNodeHandle *)malloc(sizeof(ValueNodeHandle) * tuple_size);
  ret = MSGetValueTuple(res_mgr, tuple, value_tuple_node);

  for (int i = 0; i < tuple_size; i++) {
    printf("Got FP32 element form tuple :%f , Ret: %d \n", MSGetValueFloat(value_tuple_node[i], &ret), ret);
  }

  MSResourceManagerDestroy(res_mgr);
  printf("Call C_API success!\n");
  return 0;
}
