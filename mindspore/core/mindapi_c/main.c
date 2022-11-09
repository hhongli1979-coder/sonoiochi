#include <stdio.h>
#include <stdbool.h>
#include "mindapi_c/ir/func_graph.h"
#include "mindapi_c/ir/anf.h"
#include "mindapi_c/ir/value.h"
#include "mindapi_c/ir/primitive.h"
#include "mindapi_c/ir/abstract.h"
#include "mindapi_c/ir/shape.h"
#include "mindapi_c/base/type_id.h"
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
  printf("Parameter name1: %s\n", str_buf);

  PrimitiveHandle add = MSPrimitiveCreate(res_mgr, "add");
  ValueNodeHandle value_node_1 = MSValueNode(res_mgr, add);

  /// test Primitive set and get attr
  (void)MSPrimitiveGetName(add, str_buf, 10);
  printf("Primitive name: %s\n", str_buf);
  ValueHandle attr_value = MSMakeValueBool(res_mgr, true);
  (void)MSPrimitiveAddAttr(add, "r_u_ok", attr_value);
  ValueHandle attr_value_get = MSPrimitiveGetAttr(res_mgr, add, "r_u_ok");
  bool ok_or_not = MSGetValueBool(attr_value_get, &ret);
  printf("Primitive attr value: %d\n", ok_or_not);
  (void)MSPrimitiveEraseAttr(add, "r_u_ok");
  bool has_attr = MSPrimitiveHasAttr(add, "r_u_ok", &ret);
  printf("Primitive has attr?: %d\n", has_attr);

  ValueHandle value = MSMakeValueInt64(res_mgr, 1);
  ValueNodeHandle value_node_2 = MSValueNode(res_mgr, value);
  ValueHandle value_get = MSValueNodeGetValue(res_mgr, value_node_2);
  printf("value_node_2 get value :%ld , Ret: %d \n", MSGetValueInt64(value_get, &ret), ret);

  AnfNodeHandle nodes[] = {value_node_1, x, value_node_2};
  CNodeHandle cnode = MSFuncGraphNewCNode(res_mgr, fg, nodes, 3);
  ret = MSFuncGraphSetOutput(fg, cnode, false);
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }

  // test node judgement function
  bool is_cnode_with_prim = IsCNodeWithPrimitive(cnode, add, &ret);
  printf("Is [cnode] a CNode With Primitive?: %d\n", is_cnode_with_prim);
  bool is_prim = IsPrimitive(value_node_1, add, &ret);
  printf("Is [value_node_1] a Primitive ValueNode?: %d\n", is_prim);
  bool is_data_node = IsDataNode(x, &ret);
  printf("Is [x] a Data Node?: %d\n", is_data_node);

  // test getting func graph input and output
  size_t input_num_1 = MSFuncGraphGetInputsNum(fg, &ret);
  printf("Input number of graph: %ld\n", input_num_1);
  AnfNodeHandle *input_nodes_1 = (AnfNodeHandle *)malloc(sizeof(AnfNodeHandle) * input_num_1);
  ret = MSFuncGraphGetInputs(res_mgr, fg, input_nodes_1);
  ret = MSParameterGetName(input_nodes_1[0], str_buf, 10);
  printf("Parameter name2: %s\n", str_buf);

  AnfNodeHandle out_node = MSFuncGraphGetOutput(res_mgr, fg);
  AnfNodeHandle cnode_1 = MSCNodeGetInput(res_mgr, out_node, 1);
  ret = MSParameterGetName(cnode_1, str_buf, 10);
  printf("Parameter name3: %s\n", str_buf);

  size_t input_num_2 = MSCNodeGetInputsNum(out_node, &ret);
  printf("Input number of CNode: %ld\n", input_num_2);
  AnfNodeHandle *input_nodes_2 = (AnfNodeHandle *)malloc(sizeof(AnfNodeHandle) * input_num_2);
  ret = MSCNodeGetInputs(res_mgr, out_node, input_nodes_2);
  ret = MSParameterGetName(input_nodes_2[1], str_buf, 10);
  printf("Input parameter's name of CNode: %s\n", str_buf);

  // test get & set abstract
  AbstractBaseHandle abs = MSParameterGetAbstract(res_mgr, input_nodes_2[1]);
  ret = MSParameterSetAbstract(input_nodes_2[1], abs);
  if (ret != RET_OK) {
    MSResourceManagerDestroy(res_mgr);
    return 1;
  }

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
  ValueHandle vfp1 = MSMakeValueFloat32(res_mgr, 1.2);
  ValueHandle vfp2 = MSMakeValueFloat32(res_mgr, 3.14);
  ValueHandle vfp3 = MSMakeValueFloat32(res_mgr, 9.8);
  ValueHandle values[] = {vfp1, vfp2, vfp3};
  ValueHandle tuple = MSMakeValueTuple(res_mgr, values, 3);

  printf("Got Int64 :%ld , Ret: %d \n", MSGetValueInt64(value, &ret), ret);

  ValueHandle v_str = MSMakeValueString(res_mgr, "Great!");
  char str_buff100[100];
  ret = MSGetValueString(v_str, str_buff100, 20);
  printf("Got String :%s , Ret: %d \n", str_buff100, ret);

  size_t tuple_size = MSGetValueTuplenNum(tuple);
  ValueHandle *value_tuple_node = (ValueHandle *)malloc(sizeof(ValueHandle) * tuple_size);
  ret = MSGetValueTuple(res_mgr, tuple, value_tuple_node);
  printf("Got FP32 element form tuple: \n");
  for (int i = 0; i < tuple_size; i++) {
    printf("value: %f, Ret: %d \n", MSGetValueFloat(value_tuple_node[i], &ret), ret);
  }

  // test type and shape and abstract tensor
  __INT64_TYPE__ shape_value[] = {1, 5, 5, 3};
  AbstractTensorHandle abs_tensor = MSAbstractTensorCreate(res_mgr, kNumberTypeFloat32, shape_value, 4);
  AbstractBaseHandle abs_2 = MSAbstractTensorGetElement(res_mgr, abs_tensor);
  // TypeHandle type = MSTypeGetType(kNumberTypeInt32);
  //(void)MSAbstractTensorSetType(abs_tensor, type);
  // TypeHandle type_get = MSAbstractTensorGetType(res_mgr, abs_tensor);
  // TypeID type_id = MSTypeTypeID(type_get);
  // printf("The type id of abstract tensor: %d\n", type_id);
  ValueHandle v_int = MSMakeValueInt32(res_mgr, 456);
  (void)MSAbstractTensorSetValue(abs_tensor, v_int);
  ValueHandle v_int_get = MSAbstractTensorGetValue(res_mgr, abs_tensor);
  int v_int_act = MSGetValueInt32(v_int_get, &ret);
  printf("The value of abstract tensor: %d\n", v_int_act);

  __INT64_TYPE__ new_shape_value[] = {2, 3, 4, 5, 6};
  ShapeHandle new_shape = MSShapeCreate(res_mgr, new_shape_value, 5);
  (void)MSAbstractTensorSetShape(abs_tensor, new_shape);
  ShapeHandle shape_get = MSAbstractTensorGetShape(res_mgr, abs_tensor);
  size_t dim = MSShapeGetDim(shape_get, &ret);
  __INT64_TYPE__ *shape_vec = (__INT64_TYPE__ *)malloc(sizeof(__INT64_TYPE__) * dim);
  (void)MSShapeGetShape(shape_get, shape_vec);
  printf("Got shape form abstract tensor: ");
  for (int i = 0; i < dim; i++) {
    printf("%ld, ", shape_vec[i]);
  }

  MSResourceManagerDestroy(res_mgr);
  free(input_nodes_1);
  free(input_nodes_2);
  free(value_tuple_node);
  printf("Call C_API success!\n");
  return 0;
}
