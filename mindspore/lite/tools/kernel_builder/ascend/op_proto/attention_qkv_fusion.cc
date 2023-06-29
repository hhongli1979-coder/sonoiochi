#include "attention_qkv_fusion.h"
namespace ge {

IMPLEMT_COMMON_INFERFUNC(AttentionQKVFusionInferShape) {
  TensorDesc x1_des = op.GetInputDescByName("x1");
  TensorDesc x2_des = op.GetInputDescByName("x2");
  TensorDesc bias_des = op.GetInputDescByName("bias");
  TensorDesc y_des = op.GetInputDescByName("y");

  Shape x1_shape = x1_des.GetShape();
  Shape x2_shape = x2_des.GetShape();
  Shape bias_shape = bias_des.GetShape();

  // infer shape
  y_des.SetDataType(x1_des.GetDataType());
  y_des.SetShape(x1_des.GetShape());
  return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(AttentionQKVFusion, AttentionQKVFusionVerify) {
  // check DataType
  DataType input_type_x1 = op.GetInputDescByName("x1").GetDataType();
  DataType input_type_x2 = op.GetInputDescByName("x2").GetDataType();
  DataType input_type_bias = op.GetInputDescByName("bias").GetDataType();
  DataType input_type_y = op.GetInputDescByName("y").GetDataType();
  if (input_type_x1 != input_type_y || input_type_x2 != input_type_y || input_type_bias != input_type_y) {
    return GRAPH_FAILED;
  }
  if (input_type_x1 != DT_FLOAT16) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

COMMON_INFER_FUNC_REG(AttentionQKVFusion, AttentionQKVFusionInferShape);
VERIFY_FUNC_REG(AttentionQKVFusion, AttentionQKVFusionVerify);

}  // namespace ge
