/*
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "inc/ops/nn_pooling_ops.h"
#include "custom_op_proto/cust_nn_ops.h"
#include "register/op_impl_registry.h"
#include "utils/util.h"
#include "utils/common_shape_fns.h"

namespace ge {
// ---------------AdaptiveAvgPool2D-------------------
CUST_IMPLEMT_INFERFUNC(AdaptiveAvgPool2D, AdaptiveAvgPool2dInferShape) {
  OP_LOGI(TbeGetName(op).c_str(), " AdaptiveAvgPool2d inferShape begin!");
  const size_t DIM_SIZE2 = 2;
  auto input_tensor_desc = op.GetInputDescByName("x");
  auto shape = input_tensor_desc.GetShape();
  // get output_size
  std::vector<int64_t> ouput_size_list;
  if (GRAPH_SUCCESS != op.GetAttr("output_size", ouput_size_list)) {
    OP_LOGE(TbeGetName(op).c_str(), "GetOpAttr ouput_size_list failed!");
    return GRAPH_FAILED;
  }
  // check output size
  if (ouput_size_list.size() != DIM_SIZE2) {
    OP_LOGE(TbeGetName(op).c_str(), "length of output_size must be 2");
    return GRAPH_FAILED;
  }
  std::vector<int64_t> dims_input = shape.GetDims();
  // set output shape
  std::vector<int64_t> dim_vector;
  for (size_t i = 0; i < dims_input.size(); i++) {
    int64_t dims = dims_input[i];
    dim_vector.push_back(dims);
  }
  size_t index0 = dims_input.size() - 2;
  size_t index1 = dims_input.size() - 1;
  if (ouput_size_list[0] > 0) {
    dim_vector[index0] = ouput_size_list[0];
  }
  if (ouput_size_list[1] > 0) {
    dim_vector[index1] = ouput_size_list[1];
  }
  TensorDesc td = op.GetOutputDescByName("y");
  DataType input_dtype = input_tensor_desc.GetDataType();
  Shape output_shape(dim_vector);
  td.SetShape(output_shape);
  td.SetDataType(input_dtype);
  (void)op.UpdateOutputDesc("y", td);
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(AdaptiveAvgPool2D, AdaptiveAvgPool2dVerify) { return GRAPH_SUCCESS; }

CUST_INFER_FUNC_REG(AdaptiveAvgPool2D, AdaptiveAvgPool2dInferShape);
CUST_VERIFY_FUNC_REG(AdaptiveAvgPool2D, AdaptiveAvgPool2dVerify);
// ---------------AdaptiveAvgPool2D End---------------

// ---------------AdaptiveAvgPool2DGrad-------------------
CUST_IMPLEMT_INFERFUNC(AdaptiveAvgPool2DGrad, AdaptiveAvgPool2dGradInferShape) {
  std::vector<std::string> input_infer_depends = {"orig_input_shape"};
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  op_desc->SetOpInferDepends(input_infer_depends);
  DataType input_dtype = op.GetInputDescByName("input_grad").GetDataType();
  Shape output_shape;
  Tensor orig_input_shape_tensor;
  if (op.GetInputConstData("orig_input_shape", orig_input_shape_tensor) != GRAPH_SUCCESS) {
    auto output_desc = op.GetOutputDescByName("output_grad");
    output_desc.SetDataType(input_dtype);
    output_desc.SetShape(Shape(ge::UNKNOWN_RANK));
    return op.UpdateOutputDesc("output_grad", output_desc);
  }
  MakeShapeFromShapeTensor(orig_input_shape_tensor, output_shape, op);
  TensorDesc output_grad = op.GetOutputDescByName("output_grad");
  output_grad.SetShape(output_shape);
  output_grad.SetDataType(input_dtype);
  return op.UpdateOutputDesc("output_grad", output_grad);
}

CUST_INFER_FUNC_REG(AdaptiveAvgPool2DGrad, AdaptiveAvgPool2dGradInferShape);
// ---------------AdaptiveAvgPool2DGrad END-------------------

// --------- AdaptiveAvgPool3d ---------------
IMPLEMT_COMMON_INFERFUNC(AdaptiveAvgPool3dInferShape) {
  map<int, std::string> format2str = {
    {ge::FORMAT_NCHW, "NCHW"},   {ge::FORMAT_NHWC, "NHWC"},   {ge::FORMAT_HWCN, "HWCN"},  {ge::FORMAT_DHWNC, "DHWNC"},
    {ge::FORMAT_DHWCN, "DHWCN"}, {ge::FORMAT_NDHWC, "NDHWC"}, {ge::FORMAT_NCDHW, "NCDHW"}};

  // verify the dim of output_size
  std::vector<int64_t> output_size;
  if (GRAPH_SUCCESS != op.GetAttr("output_size", output_size)) {
    OP_LOGE(TbeGetName(op).c_str(), "GetOpAttr output_size failed!");
    return GRAPH_PARAM_INVALID;
  }
  ge::AscendString op_name;
  (void)op.GetName(op_name);
  auto input_desc = op.GetInputDescByName("x");
  TensorDesc out_desc = op.GetOutputDescByName("y");

  // update data type
  DataType input_type = input_desc.GetDataType();
  out_desc.SetDataType(input_type);

  // update format
  Format input_format = input_desc.GetFormat();
  std::string format_str = format2str[input_format];
  if (input_format != FORMAT_NCHW) {
    OP_LOGE("AdaptiveAvgPool3d",
            "Input format only support NCHW"
            ", input format is [%s]",
            format_str.c_str());
    return GRAPH_FAILED;
  }
  out_desc.SetFormat(input_format);

  std::vector<int64_t> input_size_shape = input_desc.GetShape().GetDims();
  auto input_size_dim_num = input_size_shape.size();
  std::vector<int64_t> output_shape(input_size_shape.begin(), input_size_shape.end());
  auto output_size_num = output_size.size();
  if (output_size_num == 1) {
    for (uint64_t i = input_size_dim_num - 3; i < input_size_dim_num; ++i) {
      if (output_size[0] < 0) {
        continue;
      }
      output_shape[i] = output_size[0];
    }
  } else if (output_size_num == 3) {
    for (uint64_t i = input_size_dim_num - 3; i < input_size_dim_num; ++i) {
      auto data = output_size[i - input_size_dim_num + 3];
      if (data < 0) {
        continue;
      }
      output_shape[i] = data;
    }
  } else {
    OP_LOGE("AdaptiveAvgPool3d", "Shape of output_size is invalid");
    return GRAPH_FAILED;
  }

  out_desc.SetShape(Shape(output_shape));
  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE("AdaptiveAvgPool3d", "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(AdaptiveAvgPool3d, AdaptiveAvgPool3dInferShape);
// --------- AdaptiveAvgPool3d end---------------

// --------- AdaptiveAvgPool3dGrad ---------------
CUST_IMPLEMT_VERIFIER(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradVerify) {
  auto input_grad_desc = op.GetInputDescByName("input_grad");
  auto orig_input_shape_desc = op.GetInputDescByName("orig_input_shape");
  ge::AscendString op_name;
  (void)op.GetName(op_name);

  auto orig_input_shape_dim = orig_input_shape_desc.GetShape().GetDimNum();
  if (orig_input_shape_dim != 1) {
    OP_LOGE("AdaptiveAvgPool3dGrad", "Num Dim of orig_input_shape is invalid");
    return GRAPH_PARAM_INVALID;
  }

  auto orig_input_dim_num = orig_input_shape_desc.GetShape().GetShapeSize();
  auto input_grad_dim_num = input_grad_desc.GetShape().GetDimNum();

  if (orig_input_dim_num != static_cast<int64_t>(input_grad_dim_num)) {
    OP_LOGE("AdaptiveAvgPool3dGrad", "Num Dim of orig_input and input_grad should be the same");
    return GRAPH_PARAM_INVALID;
  }

  return GRAPH_SUCCESS;
}

IMPLEMT_COMMON_INFERFUNC(AdaptiveAvgPool3dGradInferShape) {
  map<int, std::string> format2str = {
    {ge::FORMAT_NCHW, "NCHW"},   {ge::FORMAT_NHWC, "NHWC"},   {ge::FORMAT_HWCN, "HWCN"},  {ge::FORMAT_DHWNC, "DHWNC"},
    {ge::FORMAT_DHWCN, "DHWCN"}, {ge::FORMAT_NDHWC, "NDHWC"}, {ge::FORMAT_NCDHW, "NCDHW"}};

  auto input_desc = op.GetInputDescByName("input_grad");
  auto orig_input_shape_desc = op.GetInputDescByName("orig_input_shape");
  TensorDesc out_desc = op.GetOutputDescByName("output_grad");
  ge::AscendString op_name;
  (void)op.GetName(op_name);

  // update format
  Format input_format = input_desc.GetFormat();
  std::string format_str = format2str[input_format];
  if (input_format != FORMAT_NCHW) {
    OP_LOGE("AdaptiveAvgPool3dGrad",
            "Input format only support NCHW"
            ", input format is [%s]",
            format_str.c_str());
    return GRAPH_FAILED;
  }
  out_desc.SetFormat(input_format);

  // update data type
  DataType input_type = input_desc.GetDataType();
  out_desc.SetDataType(input_type);

  // infer shape
  Tensor orig_input_size_tensor;
  if (op.GetInputConstData("orig_input_shape", orig_input_size_tensor) != GRAPH_SUCCESS) {
    OP_LOGE("AdaptiveAvgPool3dGrad", "failed to get tensor from output_size");
    return GRAPH_FAILED;
  }

  int32_t *orig_input_size_data = reinterpret_cast<int32_t *>(orig_input_size_tensor.GetData());
  if (orig_input_size_data == nullptr) {
    OP_LOGE("AdaptiveAvgPool3dGrad", "output_size data is invalid");
    return GRAPH_PARAM_INVALID;
  }

  auto input_size_dim_num = input_desc.GetShape().GetDimNum();
  std::vector<int64_t> output_shape(input_size_dim_num);

  for (uint64_t i = 0; i < input_size_dim_num; ++i) {
    output_shape[i] = orig_input_size_data[i];
  }

  out_desc.SetShape(Shape(output_shape));
  if (op.UpdateOutputDesc("output_grad", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE("AdaptiveAvgPool3dGrad", "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradInferShape);
CUST_VERIFY_FUNC_REG(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradVerify);
// --------- AdaptiveAvgPool3dGrad end---------------

// --------- AdaptiveMaxPool3d---------------
CUST_IMPLEMT_INFERFUNC(AdaptiveMaxPool3d, AdaptiveMaxPool3dInferShape) {
  TensorDesc input = op.GetInputDesc(0);
  TensorDesc output_size = op.GetInputDesc(1);
  TensorDesc output = op.GetOutputDesc(0);
  TensorDesc argmax = op.GetOutputDesc(1);

  const size_t input_num_dims = input.GetShape().GetDimNum();
  const std::vector<int64_t> output_size_shape = output_size.GetShape().GetDims();
  if ((input_num_dims == 4 || input_num_dims == 5) == false) {
    OP_LOGE(TbeGetName(op), "Input dimensions must be equal to 4 or 5.");
    return GRAPH_FAILED;
  }
  if (output_size_shape.size() != 1) {
    OP_LOGE(TbeGetName(op), "output_size dim should be equal to 1.");
    return GRAPH_FAILED;
  }
  if (output_size_shape[0] != 3) {
    OP_LOGE(TbeGetName(op), "output_size shape[0] should be equal to 3.");
    return GRAPH_FAILED;
  }

  DataType input_dtype = input.GetDataType();
  Shape output_shape(UNKNOWN_SHAPE);
  output.SetDataType(input_dtype);
  output.SetShape(output_shape);
  argmax.SetDataType(DT_INT32);
  argmax.SetShape(output_shape);
  (void)op.UpdateOutputDesc("y", output);
  (void)op.UpdateOutputDesc("argmax", argmax);
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(AdaptiveMaxPool3d, AdaptiveMaxPool3dVerify) { return GRAPH_SUCCESS; }

CUST_INFER_FUNC_REG(AdaptiveMaxPool3d, AdaptiveMaxPool3dInferShape);
CUST_VERIFY_FUNC_REG(AdaptiveMaxPool3d, AdaptiveMaxPool3dVerify);
// --------- AdaptiveMaxPool3d END---------------

// --------- AdaptiveMaxPool2dGrad---------------
CUST_IMPLEMT_INFERFUNC(AdaptiveMaxPool2dGrad, AdaptiveMaxPool2dGradInferShape) {
  TensorDesc input_grad = op.GetOutputDescByName("x_grad");
  TensorDesc input = op.GetInputDescByName("x");
  DataType input_dtype = input.GetDataType();
  Shape input_shape = input.GetShape();
  input_grad.SetShape(input_shape);
  input_grad.SetDataType(input_dtype);
  if (op.UpdateOutputDesc("x_grad", input_grad) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(AdaptiveMaxPool2dGrad, AdaptiveMaxPool2dGradVerify) { return GRAPH_SUCCESS; }

CUST_INFER_FUNC_REG(AdaptiveMaxPool2dGrad, AdaptiveMaxPool2dGradInferShape);
CUST_VERIFY_FUNC_REG(AdaptiveMaxPool2dGrad, AdaptiveMaxPool2dGradVerify);
// --------- AdaptiveMaxPool2dGrad END---------------

// --------- AdaptiveMaxPool3dGrad---------------
CUST_IMPLEMT_INFERFUNC(AdaptiveMaxPool3dGrad, AdaptiveMaxPool3dGradInferShape) {
  TensorDesc output_grad = op.GetOutputDescByName("output_grad");
  TensorDesc input = op.GetInputDescByName("x");
  DataType input_dtype = input.GetDataType();
  Shape input_shape = input.GetShape();
  output_grad.SetShape(input_shape);
  output_grad.SetDataType(input_dtype);
  if (op.UpdateOutputDesc("output_grad", output_grad) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(AdaptiveMaxPool3dGrad, AdaptiveMaxPool3dGradVerify) { return GRAPH_SUCCESS; }

CUST_INFER_FUNC_REG(AdaptiveMaxPool3dGrad, AdaptiveMaxPool3dGradInferShape);
CUST_VERIFY_FUNC_REG(AdaptiveMaxPool3dGrad, AdaptiveMaxPool3dGradVerify);
// --------- AdaptiveMaxPool3dGrad END---------------

// -------------------DataFormatVecPermute---------------------
IMPLEMT_INFERFUNC(DataFormatVecPermute, DataFormatVecPermuteInfer) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  auto x_desc = op_desc->MutableInputDesc(0);

  std::vector<std::pair<int64_t, int64_t>> range;
  if (x_desc->GetShapeRange(range) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  DataType y_type = x_desc->GetDataType();

  auto y_desc = op_desc->MutableOutputDesc(0);
  y_desc->SetShape(x_desc->GetShape());
  y_desc->SetShapeRange(range);
  y_desc->SetDataType(y_type);

  return GRAPH_SUCCESS;
}

INFER_FUNC_REG(DataFormatVecPermute, DataFormatVecPermuteInfer);
// -------------------DataFormatVecPermute End---------------------

// -------------------MaxPool3DWithArgmax---------------------
IMPLEMT_INFERFUNC(MaxPool3DWithArgmax, MaxPool3DWithArgmaxInferShape) {
  TensorDesc inputDesc = op.GetInputDescByName("x");
  auto inputShape = inputDesc.GetShape().GetDims();
  DataType inputDtype = inputDesc.GetDataType();
  TensorDesc argmaxDesc = op.GetOutputDescByName("argmax");
  TensorDesc outputDesc = op.GetOutputDescByName("y");
  std::vector<int64_t> stridesList;
  op.GetAttr("strides", stridesList);
  std::vector<int64_t> kernelList;
  op.GetAttr("ksize", kernelList);
  int64_t dOut = (inputShape[1] - kernelList[2]) / stridesList[2] + 1;
  int64_t hOut = (inputShape[3] - kernelList[3]) / stridesList[3] + 1;
  int64_t wOut = (inputShape[4] - kernelList[4]) / stridesList[4] + 1;
  int64_t alignedBmLine;
  alignedBmLine = (wOut * hOut % 16 == 0) ? (wOut * hOut) : (((int64_t)(wOut * hOut / 16) + 1) * 16);
  std::vector<int64_t> argShapeVec;
  argShapeVec.push_back(inputShape[0]);
  argShapeVec.push_back(dOut);
  argShapeVec.push_back(inputShape[2] * kernelList[2] * kernelList[3] * kernelList[4]);
  argShapeVec.push_back((int64_t)(alignedBmLine / 16));
  argShapeVec.push_back(inputShape[5]);
  Shape argmaxShape(argShapeVec);
  argmaxDesc.SetShape(argmaxShape);
  argmaxDesc.SetDataType(DT_UINT16);
  (void)op.UpdateOutputDesc("argmax", argmaxDesc);
  std::vector<int64_t> outShapeVec{inputShape[0], dOut, inputShape[2], hOut, wOut, inputShape[5]};
  Shape outputShape(outShapeVec);
  outputDesc.SetShape(outputShape);
  outputDesc.SetDataType(inputDtype);
  (void)op.UpdateOutputDesc("y", outputDesc);
  return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(MaxPool3DWithArgmax, MaxPool3DWithArgmaxVerify) {
  // verify in infer func
  return GRAPH_SUCCESS;
}

INFER_FUNC_REG(MaxPool3DWithArgmax, MaxPool3DWithArgmaxInferShape);
VERIFY_FUNC_REG(MaxPool3DWithArgmax, MaxPool3DWithArgmaxVerify);
//-------------------MaxPool3DWithArgmax---------------------

//-------------------FractionalMaxPool---------------------
IMPLEMT_INFERFUNC(FractionalMaxPool, FractionalMaxPoolInfer) {
  auto tensor = op.get_input_desc_x();
  Shape input_value;

  if (WithRank(tensor, 4, input_value, op) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(
      TbeGetName(op),
      ConcatString("call WithRank failed, ", GetShapeErrMsg(0, DebugString(tensor.GetShape().GetDims()), "4D")));
    return GRAPH_FAILED;
  }
  std::vector<float> pooling_ratio;
  pooling_ratio = op.get_attr_pooling_ratio();
  if (pooling_ratio.size() != 4) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(
      TbeGetName(op), GetAttrSizeErrMsg("pooling_ratio", DebugString(tensor.GetShape().GetDims()), "4D"));
    return GRAPH_FAILED;
  }

  std::vector<int64_t> output_dims;
  for (int i = 0; i < 4; ++i) {
    int64_t dim = input_value.GetDim(i);
    if (dim != UNKNOWN_DIM) {
      auto real_dim = static_cast<int64_t>(dim / pooling_ratio[i]);
      if (real_dim < 0) {
        string err_msg = ConcatString("size computed for ", i, "th dim of output[y] is ", real_dim);
        AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
        return GRAPH_FAILED;
      }
      output_dims.push_back(real_dim);
    } else {
      output_dims.push_back(UNKNOWN_DIM);
    }
  }

  TensorDesc y_desc = op.GetOutputDescByName("y");
  y_desc.SetShape(Shape(output_dims));
  y_desc.SetDataType(op.GetInputDescByName("x").GetDataType());
  if (op.UpdateOutputDesc("y", y_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), std::string("update output[y] desc failed."));
    return GRAPH_FAILED;
  }

  TensorDesc row_pooling_desc = op.GetOutputDescByName("row_pooling_sequence");
  row_pooling_desc.SetShape(Shape({output_dims[1] + 1}));
  row_pooling_desc.SetDataType(DT_INT64);
  if (op.UpdateOutputDesc("row_pooling_sequence", row_pooling_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), std::string("update output[row_pooling_sequence] desc failed."));
    return GRAPH_FAILED;
  }

  TensorDesc col_pooling_desc = op.GetOutputDescByName("col_pooling_sequence");
  col_pooling_desc.SetShape(Shape({output_dims[2] + 1}));
  col_pooling_desc.SetDataType(DT_INT64);
  if (op.UpdateOutputDesc("col_pooling_sequence", col_pooling_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), std::string("update output[col_pooling_sequence] desc failed."));
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

INFER_FUNC_REG(FractionalMaxPool, FractionalMaxPoolInfer);
//-------------------FractionalMaxPool END---------------------

//-------------------FractionalMaxPoolGrad---------------------
IMPLEMT_INFERFUNC(FractionalMaxPoolGrad, FractionalMaxPoolGradInfer) {
  Shape input_shape;
  if (WithRank(op.GetInputDesc(0), 4, input_shape, op) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(
      TbeGetName(op), ConcatString("call WithRank failed, ",
                                   GetShapeErrMsg(0, DebugString(op.GetInputDesc(0).GetShape().GetDims()), "4D")));
    return GRAPH_FAILED;
  }

  auto type = op.GetInputDescByName("orig_input").GetDataType();
  TensorDesc output_desc = op.GetOutputDescByName("y");
  output_desc.SetShape(Shape(input_shape));
  output_desc.SetDataType(type);
  if (op.UpdateOutputDesc("y", output_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), std::string("update output[y] desc failed"));
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

INFER_FUNC_REG(FractionalMaxPoolGrad, FractionalMaxPoolGradInfer);
//-------------------FractionalMaxPoolGrad END---------------------

//-------------------MaxPool3DGradWithArgMax---------------------
CUST_IMPLEMT_VERIFIER(MaxPool3DGradWithArgmax, MaxPool3DGradWithArgmaxVerify) {
  const size_t DIM_SIZE1 = 1;
  const size_t DIM_SIZE3 = 3;
  const size_t DIM_SIZE5 = 5;

  std::vector<int32_t> ksizeList;
  if (GRAPH_SUCCESS != op.GetAttr("ksize", ksizeList)) {
    std::string err_msg = GetInputInvalidErrMsg("ksize");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if ((ksizeList.size() != DIM_SIZE1) && (ksizeList.size() != DIM_SIZE3)) {
    string excepted_size = ConcatString(DIM_SIZE1, " or ", DIM_SIZE3);
    std::string err_msg = GetAttrSizeErrMsg("ksizeList", ConcatString(ksizeList.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  std::vector<int32_t> stridesList;
  if (GRAPH_SUCCESS != op.GetAttr("strides", stridesList)) {
    std::string err_msg = GetInputInvalidErrMsg("strides");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if ((stridesList.size() != DIM_SIZE1) && (stridesList.size() != DIM_SIZE3)) {
    string excepted_size = ConcatString(DIM_SIZE1, " or ", DIM_SIZE3);
    std::string err_msg = GetAttrSizeErrMsg("stridesList", ConcatString(stridesList.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  std::vector<int32_t> padsList;
  if (GRAPH_SUCCESS != op.GetAttr("pads", padsList)) {
    std::string err_msg = GetInputInvalidErrMsg("pads");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if ((padsList.size() != DIM_SIZE1) && (padsList.size() != DIM_SIZE3)) {
    string excepted_size = ConcatString(DIM_SIZE1, " or ", DIM_SIZE3);
    std::string err_msg = GetAttrSizeErrMsg("padsList", ConcatString(padsList.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  std::vector<int32_t> dilationList;
  if (GRAPH_SUCCESS != op.GetAttr("dilation", dilationList)) {
    std::string err_msg = GetInputInvalidErrMsg("dilation");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if ((dilationList.size() != DIM_SIZE1) && (dilationList.size() != DIM_SIZE3) && (dilationList.size() != DIM_SIZE5)) {
    string excepted_value = ConcatString(DIM_SIZE1, " or ", DIM_SIZE3, " or ", DIM_SIZE5);
    std::string err_msg = GetAttrSizeErrMsg("dilationList", ConcatString(dilationList.size()), excepted_value);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  bool ceilMode = false;
  if (GRAPH_SUCCESS != op.GetAttr("ceil_mode", ceilMode)) {
    std::string err_msg = GetInputInvalidErrMsg("ceil_mode");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  std::string data_format;
  if (op.GetAttr("data_format", data_format) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "get attr data_format failed.");
    return GRAPH_FAILED;
  }
  if (data_format != "NCDHW") {
    OP_LOGE(TbeGetName(op).c_str(), "Attr data_format(%s) only support NCDHW.", data_format.c_str());
    return GRAPH_FAILED;
  }

  int dtype = 0;
  if (GRAPH_SUCCESS != op.GetAttr("dtype", dtype)) {
    std::string err_msg = GetInputInvalidErrMsg("dtype");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  CHECK_PTR_NULL(op_desc, "op desc", return GRAPH_FAILED);
  auto grads_desc = op_desc->MutableInputDesc("grads");
  CHECK_PTR_NULL(grads_desc, "grads desc", return GRAPH_FAILED);
  vector<int64_t> grads_shape = grads_desc->MutableShape().GetDims();
  if (grads_shape.size() != DIM_SIZE5 && !IsUnknownRankShape(grads_shape)) {
    OP_LOGE(TbeGetName(op).c_str(), "grads_shape's dim expect: %lu, but real: %lu.", DIM_SIZE5, grads_shape.size());
    return GRAPH_FAILED;
  }

  TensorDesc inputDesc = op.GetInputDescByName("x");
  vector<int64_t> inputShape = inputDesc.GetShape().GetDims();
  if (inputShape.size() != DIM_SIZE5) {
    OP_LOGE(TbeGetName(op).c_str(), "input x's dim expect: %lu, but real: %lu.", DIM_SIZE5, inputShape.size());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(MaxPool3DGradWithArgmax, MaxPool3DGradWithArgmaxInferShape) {
  auto shape = op.GetInputDescByName("x").GetShape();
  auto shape_dims = shape.GetDims();
  TensorDesc td = op.GetOutputDescByName("y");
  td.SetShape(shape);
  td.SetDataType(op.GetInputDescByName("x").GetDataType());
  (void)op.UpdateOutputDesc("y", td);
  return GRAPH_SUCCESS;
}
CUST_INFER_FUNC_REG(MaxPool3DGradWithArgmax, MaxPool3DGradWithArgmaxInferShape);
CUST_VERIFY_FUNC_REG(MaxPool3DGradWithArgmax, MaxPool3DGradWithArgmaxVerify);
//-------------------MaxPool3DGradWithArgMax---------------------

//-------------------NthElement---------------------
IMPLEMT_INFERFUNC(NthElement, NthElementInfer) {
  std::vector<std::string> input_infer_depends = {"n"};
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  op_desc->SetOpInferDepends(input_infer_depends);
  Shape x_shape;
  auto x_tensor = op.get_input_desc_x();
  if (WithRankAtLeast(x_tensor, 1, x_shape, op) != GRAPH_SUCCESS) {
    std::string err_msg =
      ConcatString("failed to call WithRankAtLeast function, ", "input[x] rank must be at least 1D, but got rank[",
                   op.get_input_desc_x().GetShape().GetDimNum(), "]");
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  Tensor n_tensor;
  int64_t n_dim = 0;
  if (op.GetInputConstData("n", n_tensor) != GRAPH_SUCCESS) {
    n_dim = ge::UNKNOWN_DIM;
  } else {
    if (MakeDimForScalarInput(n_tensor, n_dim, op) != GRAPH_SUCCESS) {
      AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), std::string("failed to call MakeDimForScalarInput function, "
                                                                    "get input n shape failed"));
      return GRAPH_FAILED;
    }
  }

  int64_t existing = x_shape.GetDimNum();
  int64_t last_input_dim = x_shape.GetDim(existing - 1);
  if ((last_input_dim != ge::UNKNOWN_DIM) && (n_dim != ge::UNKNOWN_DIM) && (last_input_dim <= n_dim)) {
    std::string err_msg =
      ConcatString("input[x] last dim value[", last_input_dim, "] must be greater than [", n_dim, "]");
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  Shape output_shape;
  if (SubShape(x_shape, 0, -1, 1, output_shape, op) != GRAPH_SUCCESS) {
    std::string err_msg = ConcatString("failed to call SubShape function, input[x] shape[",
                                       DebugString(x_shape.GetDims()), "], start[0], end[-1], stride[1]");
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  TensorDesc y_tensor = op.GetOutputDescByName("y");
  y_tensor.SetDataType(x_tensor.GetDataType());
  y_tensor.SetShape(output_shape);
  return op.UpdateOutputDesc("y", y_tensor);
}

INFER_FUNC_REG(NthElement, NthElementInfer);
//-------------------NthElement END---------------------

static bool CheckListEmpty(const std::string &opName, const std::vector<int64_t> &list, const std::string &attrName) {
  if (list.empty()) {
    OP_LOGE(opName.c_str(), "the %s is empty !", attrName.c_str());
    return false;
  }
  return true;
}

static std::vector<int64_t> GetAttrValue(const ge::Operator &op, const std::string &key_name) {
  std::vector<int64_t> list;
  AscendString op_name;
  CHECK(op.GetName(op_name) != GRAPH_SUCCESS, OP_LOGE("", "failed to get op_name"), return list);
  if (ge::GRAPH_SUCCESS != op.GetAttr(key_name.c_str(), list)) {
    CUBE_INNER_ERR_REPORT(op_name.GetString(), "GetOpAttr ConstValue failed!");
  }

  return list;
}

// ---------------------MaxUnpool2D---------------------
CUST_IMPLEMT_VERIFIER(MaxUnpool2D, MaxUnpool2DVerify) {
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCHW" && data_format != "NHWC") {
      string expected_format_list = ConcatString("NCHW, NHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }
  std::vector<int64_t> ksize;
  ksize = GetAttrValue(op, "ksize");
  std::vector<int64_t> strides;
  strides = GetAttrValue(op, "strides");
  std::vector<int64_t> pads;
  pads = GetAttrValue(op, "pads");

  if (!CheckListEmpty(TbeGetName(op).c_str(), ksize, "ksize") ||
      !CheckListEmpty(TbeGetName(op).c_str(), strides, "strides") ||
      !CheckListEmpty(TbeGetName(op).c_str(), pads, "pads")) {
    std::string err_msg = OtherErrMsg("The ksize or strides or pads is empty!");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (ksize.size() != 4 || strides.size() != 4 || pads.size() != 4) {
    string excepted_size = ConcatString("4");
    std::string err_msg =
      GetAttrSizeErrMsg("ksize.size or strides.size or pads.size", std::to_string(ksize.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NCHW" &&
      (ksize[0] != 1 || ksize[1] != 1 || strides[0] != 1 || strides[1] != 1 || pads[0] != 1 || pads[1] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[1], "and", strides[0], "and", strides[1], "and", pads[0], "and", pads[1]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[1] and strides[0] and strides[1] and pads[0] and pads[1]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NHWC" &&
      (ksize[0] != 1 || ksize[3] != 1 || strides[0] != 1 || strides[3] != 1 || pads[0] != 1 || pads[3] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[3], "and", strides[0], "and", strides[3], "and", pads[0], "and", pads[3]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[3] and strides[0] and strides[3] and pads[0] and pads[3]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(MaxUnpool2D, MaxUnpool2DInferShape) {
  auto input_tensor_desc = op.GetInputDescByName("x");
  auto input_shape = input_tensor_desc.GetShape();

  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCHW" && data_format != "NHWC") {
      string expected_format_list = ConcatString("NCHW, NHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }

  TensorDesc td = op.GetOutputDescByName("y");
  DataType input_dtype = input_tensor_desc.GetDataType();
  std::vector<int64_t> output_shape_attr;
  output_shape_attr = GetAttrValue(op, "output_shape");

  ge::Shape output_shape;
  std::vector<int64_t> vec_kernel;
  std::vector<int64_t> vec_strides;
  std::vector<int64_t> vec_pads;
  int H_index, W_index, N_index, C_index;
  std::vector<int64_t> dim_vector;

  if (CheckListEmpty(TbeGetName(op).c_str(), output_shape_attr, "output_shape")) {
    td.SetShape(Shape(output_shape_attr));
    std::cout << "test for attr output_shape" << std::endl;
  } else {
    op.GetAttr("ksize", vec_kernel);
    op.GetAttr("strides", vec_strides);
    op.GetAttr("pads", vec_pads);

    if (data_format == "NCHW") {
      N_index = 0;
      C_index = 1;
      H_index = 2;
      W_index = 3;

    } else {
      N_index = 0;
      C_index = 3;
      H_index = 1;
      W_index = 2;
    }
    int32_t output_N = input_shape.GetDim(N_index);
    int32_t output_C = input_shape.GetDim(C_index);
    int32_t output_H =
      (input_shape.GetDim(H_index) - 1) * vec_strides[H_index] - 2 * vec_pads[H_index] + vec_kernel[H_index];
    int32_t output_W =
      (input_shape.GetDim(W_index) - 1) * vec_strides[W_index] - 2 * vec_pads[W_index] + vec_kernel[W_index];
    if (data_format == "NCHW") {
      dim_vector.push_back(output_N);
      dim_vector.push_back(output_C);
      dim_vector.push_back(output_H);
      dim_vector.push_back(output_W);
    } else {
      dim_vector.push_back(output_N);
      dim_vector.push_back(output_H);
      dim_vector.push_back(output_W);
      dim_vector.push_back(output_C);
    }
    Shape output_shape(dim_vector);
    td.SetShape(output_shape);
  }

  td.SetDataType(input_dtype);
  if (op.UpdateOutputDesc("y", td) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "UpdateOutputDesc run failed. Check whether the names of outputs are matched.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_INFER_FUNC_REG(MaxUnpool2D, MaxUnpool2DInferShape);
CUST_VERIFY_FUNC_REG(MaxUnpool2D, MaxUnpool2DVerify);
// ---------------------MaxUnpool2D---------------------

// ---------------------MaxUnpool2DGrad---------------------
CUST_IMPLEMT_VERIFIER(MaxUnpool2DGrad, MaxUnpool2DGradVerify) {
  if (!CheckTwoInputDtypeSame(op, "x", "grads")) {
    return GRAPH_FAILED;
  }
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCHW" && data_format != "NHWC") {
      string expected_format_list = ConcatString("NCHW, NHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }
  std::vector<int64_t> ksize;
  ksize = GetAttrValue(op, "ksize");
  std::vector<int64_t> strides;
  strides = GetAttrValue(op, "strides");
  std::vector<int64_t> pads;
  pads = GetAttrValue(op, "pads");

  if (!CheckListEmpty(TbeGetName(op).c_str(), ksize, "ksize") ||
      !CheckListEmpty(TbeGetName(op).c_str(), strides, "strides") ||
      !CheckListEmpty(TbeGetName(op).c_str(), pads, "pads")) {
    std::string err_msg = OtherErrMsg("The ksize or strides or pads is empty!");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (ksize.size() != 4 || strides.size() != 4 || pads.size() != 4) {
    string excepted_size = ConcatString("4");
    std::string err_msg =
      GetAttrSizeErrMsg("ksize.size or strides.size or pads.size", std::to_string(ksize.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NCHW" &&
      (ksize[0] != 1 || ksize[1] != 1 || strides[0] != 1 || strides[1] != 1 || pads[0] != 1 || pads[1] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[1], "and", strides[0], "and", strides[1], "and", pads[0], "and", pads[1]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[1] and strides[0] and strides[1] and pads[0] and pads[1]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NHWC" &&
      (ksize[0] != 1 || ksize[3] != 1 || strides[0] != 1 || strides[3] != 1 || pads[0] != 1 || pads[3] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[3], "and", strides[0], "and", strides[3], "and", pads[0], "and", pads[3]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[3] and strides[0] and strides[3] and pads[0] and pads[3]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(MaxUnpool2DGrad, MaxUnpool2DGradInferShape) {
  auto input_tensor_desc = op.GetInputDescByName("x");
  auto input_shape = input_tensor_desc.GetShape();
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCHW" && data_format != "NHWC") {
      string expected_format_list = ConcatString("NCHW, NHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }
  TensorDesc td = op.GetOutputDescByName("y");
  DataType input_dtype = input_tensor_desc.GetDataType();
  td.SetShape(input_shape);
  td.SetDataType(input_dtype);
  if (op.UpdateOutputDesc("y", td) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "UpdateOutputDesc run failed. Check whether the names of outputs are matched.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_INFER_FUNC_REG(MaxUnpool2DGrad, MaxUnpool2DGradInferShape);
CUST_VERIFY_FUNC_REG(MaxUnpool2DGrad, MaxUnpool2DGradVerify);
// ---------------------MaxUnpool2DGrad---------------------

// ---------------------MaxUnpool3D---------------------
CUST_IMPLEMT_VERIFIER(MaxUnpool3D, MaxUnpool3DVerify) {
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCDHW" && data_format != "NDHWC") {
      string expected_format_list = ConcatString("NCDHW, NDHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }
  std::vector<int64_t> ksize;
  ksize = GetAttrValue(op, "ksize");
  std::vector<int64_t> strides;
  strides = GetAttrValue(op, "strides");
  std::vector<int64_t> pads;
  pads = GetAttrValue(op, "pads");

  if (!CheckListEmpty(TbeGetName(op).c_str(), ksize, "ksize") ||
      !CheckListEmpty(TbeGetName(op).c_str(), strides, "strides") ||
      !CheckListEmpty(TbeGetName(op).c_str(), pads, "pads")) {
    std::string err_msg = OtherErrMsg("The ksize or strides or pads is empty!");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (ksize.size() != 5 || strides.size() != 5 || pads.size() != 5) {
    string excepted_size = ConcatString("5");
    std::string err_msg =
      GetAttrSizeErrMsg("ksize.size or strides.size or pads.size", std::to_string(ksize.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NCDHW" &&
      (ksize[0] != 1 || ksize[1] != 1 || strides[0] != 1 || strides[1] != 1 || pads[0] != 1 || pads[1] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[1], "and", strides[0], "and", strides[1], "and", pads[0], "and", pads[1]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[1] and strides[0] and strides[1] and pads[0] and pads[1]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NDHWC" &&
      (ksize[0] != 1 || ksize[4] != 1 || strides[0] != 1 || strides[4] != 1 || pads[0] != 1 || pads[4] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[4], "and", strides[0], "and", strides[4], "and", pads[0], "and", pads[4]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[4] and strides[0] and strides[4] and pads[0] and pads[4]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(MaxUnpool3D, MaxUnpool3DInferShape) {
  auto input_tensor_desc = op.GetInputDescByName("x");
  auto input_shape = input_tensor_desc.GetShape();
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCDHW" && data_format != "NDHWC") {
      string expected_format_list = ConcatString("NCDHW, NDHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }

  TensorDesc td = op.GetOutputDescByName("y");
  DataType input_dtype = input_tensor_desc.GetDataType();
  std::vector<int64_t> output_shape_attr;
  output_shape_attr = GetAttrValue(op, "output_shape");

  ge::Shape output_shape;
  std::vector<int64_t> vec_kernel;
  std::vector<int64_t> vec_strides;
  std::vector<int64_t> vec_pads;
  int H_index, W_index, N_index, C_index, D_index;
  std::vector<int64_t> dim_vector;

  if (CheckListEmpty(TbeGetName(op).c_str(), output_shape_attr, "output_shape")) {
    td.SetShape(Shape(output_shape_attr));
  } else {
    op.GetAttr("ksize", vec_kernel);
    op.GetAttr("strides", vec_strides);
    op.GetAttr("pads", vec_pads);

    if (data_format == "NCDHW") {
      N_index = 0;
      C_index = 1;
      D_index = 2;
      H_index = 3;
      W_index = 4;

    } else {
      N_index = 0;
      C_index = 4;
      D_index = 1;
      H_index = 2;
      W_index = 3;
    }
    int32_t output_N = input_shape.GetDim(N_index);
    int32_t output_C = input_shape.GetDim(C_index);
    int32_t output_D =
      (input_shape.GetDim(D_index) - 1) * vec_strides[D_index] - 2 * vec_pads[D_index] + vec_kernel[D_index];
    int32_t output_H =
      (input_shape.GetDim(H_index) - 1) * vec_strides[H_index] - 2 * vec_pads[H_index] + vec_kernel[H_index];
    int32_t output_W =
      (input_shape.GetDim(W_index) - 1) * vec_strides[W_index] - 2 * vec_pads[W_index] + vec_kernel[W_index];
    if (data_format == "NCDHW") {
      dim_vector.push_back(output_N);
      dim_vector.push_back(output_C);
      dim_vector.push_back(output_D);
      dim_vector.push_back(output_H);
      dim_vector.push_back(output_W);
    } else {
      dim_vector.push_back(output_N);
      dim_vector.push_back(output_D);
      dim_vector.push_back(output_H);
      dim_vector.push_back(output_W);
      dim_vector.push_back(output_C);
    }
    Shape output_shape(dim_vector);
    td.SetShape(output_shape);
  }

  td.SetDataType(input_dtype);
  if (op.UpdateOutputDesc("y", td) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "UpdateOutputDesc run failed. Check whether the names of outputs are matched.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_INFER_FUNC_REG(MaxUnpool3D, MaxUnpool3DInferShape);
CUST_VERIFY_FUNC_REG(MaxUnpool3D, MaxUnpool3DVerify);
// ---------------------MaxUnpool3D---------------------

// ---------------------MaxUnpool3DGrad---------------------
CUST_IMPLEMT_VERIFIER(MaxUnpool3DGrad, MaxUnpool3DGradVerify) {
  if (!CheckTwoInputDtypeSame(op, "x", "grads")) {
    return GRAPH_FAILED;
  }
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCDHW" && data_format != "NDHWC") {
      string expected_format_list = ConcatString("NCDHW, NDHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }
  std::vector<int64_t> ksize;
  ksize = GetAttrValue(op, "ksize");
  std::vector<int64_t> strides;
  strides = GetAttrValue(op, "strides");
  std::vector<int64_t> pads;
  pads = GetAttrValue(op, "pads");

  if (!CheckListEmpty(TbeGetName(op).c_str(), ksize, "ksize") ||
      !CheckListEmpty(TbeGetName(op).c_str(), strides, "strides") ||
      !CheckListEmpty(TbeGetName(op).c_str(), pads, "pads")) {
    std::string err_msg = OtherErrMsg("The ksize or strides or pads is empty!");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (ksize.size() != 5 || strides.size() != 5 || pads.size() != 5) {
    string excepted_size = ConcatString("5");
    std::string err_msg =
      GetAttrSizeErrMsg("ksize.size or strides.size or pads.size", std::to_string(ksize.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NCDHW" &&
      (ksize[0] != 1 || ksize[1] != 1 || strides[0] != 1 || strides[1] != 1 || pads[0] != 1 || pads[1] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[1], "and", strides[0], "and", strides[1], "and", pads[0], "and", pads[1]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[1] and strides[0] and strides[1] and pads[0] and pads[1]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NDHWC" &&
      (ksize[0] != 1 || ksize[4] != 1 || strides[0] != 1 || strides[4] != 1 || pads[0] != 1 || pads[4] != 1)) {
    string wrong_value =
      ConcatString(ksize[0], " and ", ksize[4], "and", strides[0], "and", strides[4], "and", pads[0], "and", pads[4]);
    std::string err_msg = GetAttrValueErrMsg(
      "ksize[0] and ksize[4] and strides[0] and strides[4] and pads[0] and pads[4]", wrong_value, ConcatString("1"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(MaxUnpool3DGrad, MaxUnpool3DGradInferShape) {
  auto input_tensor_desc = op.GetInputDescByName("x");
  auto input_shape = input_tensor_desc.GetShape();
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format != "NCDHW" && data_format != "NDHWC") {
      string expected_format_list = ConcatString("NCDHW, NDHWC");
      std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  }

  TensorDesc td = op.GetOutputDescByName("y");
  DataType input_dtype = input_tensor_desc.GetDataType();
  td.SetShape(input_shape);
  td.SetDataType(input_dtype);
  if (op.UpdateOutputDesc("y", td) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "UpdateOutputDesc run failed. Check whether the names of outputs are matched.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_INFER_FUNC_REG(MaxUnpool3DGrad, MaxUnpool3DGradInferShape);
CUST_VERIFY_FUNC_REG(MaxUnpool3DGrad, MaxUnpool3DGradVerify);
// ---------------------MaxUnpool3DGrad---------------------

// -----------------FractionalMaxPool3DWithFixedKsize start----------------
IMPLEMT_COMMON_INFERFUNC(FractionalMaxPool3DWithFixedKsizeInferShape) {
  const size_t DIM_SIZE1 = 1;
  const size_t DIM_SIZE3 = 3;
  const size_t DIM_SIZE4 = 4;
  const size_t DIM_SIZE5 = 5;
  TensorDesc input_desc = op.GetInputDescByName("x");
  TensorDesc random_samples_desc = op.GetInputDescByName("random_samples");
  TensorDesc out_desc = op.GetOutputDescByName("y");
  TensorDesc argmax_desc = op.GetOutputDescByName("argmax");
  Format input_format = input_desc.GetFormat();
  DataType input_type = input_desc.GetDataType();
  DataType argmax_dtype = argmax_desc.GetDataType();

  std::vector<int64_t> input_shape = input_desc.GetShape().GetDims();
  auto input_dims = input_shape.size();
  if ((input_dims != DIM_SIZE4) && (input_dims != DIM_SIZE5)) {
    OP_LOGE(TbeGetName(op).c_str(), "length of x should be 4 or 5!");
    return GRAPH_FAILED;
  }
  std::vector<int64_t> outputshapeList;
  if (GRAPH_SUCCESS != op.GetAttr("output_shape", outputshapeList)) {
    std::string err_msg = GetInputInvalidErrMsg("output_shape");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if ((outputshapeList.size() != DIM_SIZE1) && (outputshapeList.size() != DIM_SIZE3)) {
    string excepted_size = ConcatString(DIM_SIZE1, " or ", DIM_SIZE3);
    std::string err_msg = GetAttrSizeErrMsg("outputshapeList", ConcatString(outputshapeList.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (outputshapeList.size() == DIM_SIZE1) {
    for (int64_t i = 0; i < 3; i++) {
      outputshapeList[i] = outputshapeList[0];
    }
  }

  std::vector<float> ksizeList;
  if (GRAPH_SUCCESS != op.GetAttr("ksize", ksizeList)) {
    std::string err_msg = GetInputInvalidErrMsg("ksize");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if ((ksizeList.size() != DIM_SIZE1) && (ksizeList.size() != DIM_SIZE3)) {
    string excepted_size = ConcatString(DIM_SIZE1, " or ", DIM_SIZE3);
    std::string err_msg = GetAttrSizeErrMsg("ksizeList", ConcatString(ksizeList.size()), excepted_size);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  if (ksizeList.size() == DIM_SIZE1) {
    for (int64_t i = 0; i < 3; i++) {
      ksizeList[i] = ksizeList[0];
    }
  }

  std::string data_format;
  if (GRAPH_SUCCESS != op.GetAttr("data_format", data_format)) {
    std::string err_msg = GetInputInvalidErrMsg("data_format");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format != "NDHWC" && data_format != "NCDHW") {
    string expected_format_list = ConcatString("NDHWC, NCDHW");
    std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  // set data type
  out_desc.SetDataType(input_type);
  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), std::string("update output[y] desc failed."));
    return GRAPH_FAILED;
  }

  if (argmax_dtype == DT_UNDEFINED) {
    argmax_desc.SetDataType(DT_INT64);
  }
  argmax_desc.SetDataType(argmax_dtype);
  if (op.UpdateOutputDesc("argmax", argmax_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), std::string("update output[argmax] desc failed."));
    return GRAPH_FAILED;
  }

  // set  shape
  if ((input_format == FORMAT_NCDHW && data_format != "NCDHW") ||
      (input_format == FORMAT_NDHWC && data_format != "NDHWC")) {
    string expected_format = ConcatString("Format of input must be same with data_format! input_format:", input_format,
                                          ", data_format:", data_format);
    std::string err_msg = OtherErrMsg(expected_format);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  std::vector<int64_t> output_size;
  int64_t n_dim = 0;
  int64_t c_dim = 0;
  int64_t outputT = outputshapeList[0];
  int64_t outputH = outputshapeList[1];
  int64_t outputW = outputshapeList[2];

  if (input_dims == 4) {
    if (data_format == "NCDHW") {
      c_dim = input_desc.GetShape().GetDim(0);
      output_size.push_back(c_dim);
      output_size.push_back(outputT);
      output_size.push_back(outputH);
      output_size.push_back(outputW);
    } else {
      c_dim = input_desc.GetShape().GetDim(3);
      output_size.push_back(outputT);
      output_size.push_back(outputH);
      output_size.push_back(outputW);
      output_size.push_back(c_dim);
    }
  } else {
    if (data_format == "NCDHW") {
      n_dim = input_desc.GetShape().GetDim(0);
      c_dim = input_desc.GetShape().GetDim(1);
      output_size.push_back(n_dim);
      output_size.push_back(c_dim);
      output_size.push_back(outputT);
      output_size.push_back(outputH);
      output_size.push_back(outputW);
    } else {
      n_dim = input_desc.GetShape().GetDim(0);
      c_dim = input_desc.GetShape().GetDim(4);
      output_size.push_back(n_dim);
      output_size.push_back(outputT);
      output_size.push_back(outputH);
      output_size.push_back(outputW);
      output_size.push_back(c_dim);
    }
  }
  out_desc.SetFormat(input_format);
  argmax_desc.SetFormat(ge::FORMAT_ND);

  out_desc.SetShape(ge::Shape(output_size));
  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Fail to update output y!");
    return GRAPH_FAILED;
  }
  argmax_desc.SetShape(ge::Shape(output_size));
  if (op.UpdateOutputDesc("argmax", argmax_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Fail to update output argmax!");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(FractionalMaxPool3DWithFixedKsize, FractionalMaxPool3DWithFixedKsizeVerify) {
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(FractionalMaxPool3DWithFixedKsize, FractionalMaxPool3DWithFixedKsizeInferShape);
CUST_VERIFY_FUNC_REG(FractionalMaxPool3DWithFixedKsize, FractionalMaxPool3DWithFixedKsizeVerify);
// -----------------FractionalMaxPool3DWithFixedKsize end----------------

// -----------------FractionalMaxPool3DGradWithFixedKsize start----------------
IMPLEMT_COMMON_INFERFUNC(FractionalMaxPool3DGradWithFixedKsizeInferShape) {
  const size_t DIM_SIZE4 = 4;
  const size_t DIM_SIZE5 = 5;
  TensorDesc origin_input_desc = op.GetInputDescByName("origin_input");
  TensorDesc out_backprop_desc = op.GetInputDescByName("out_backprop");
  TensorDesc argmax_desc = op.GetInputDescByName("argmax");
  TensorDesc out_desc = op.GetOutputDescByName("y");
  Format input_format = origin_input_desc.GetFormat();
  DataType out_backprop_type = out_backprop_desc.GetDataType();

  std::vector<int64_t> origin_input_shape = origin_input_desc.GetShape().GetDims();
  std::vector<int64_t> out_backprop_shape = out_backprop_desc.GetShape().GetDims();
  std::vector<int64_t> argmax_shape = argmax_desc.GetShape().GetDims();
  auto origin_input_dims = origin_input_shape.size();
  auto out_backprop_dims = out_backprop_shape.size();
  auto argmax_dims = argmax_shape.size();

  if ((origin_input_dims != DIM_SIZE4) && (origin_input_dims != DIM_SIZE5)) {
    OP_LOGE(TbeGetName(op).c_str(), "length of origin_input should be 4 or 5!");
    return GRAPH_FAILED;
  }
  if ((out_backprop_dims != DIM_SIZE4) && (out_backprop_dims != DIM_SIZE5)) {
    OP_LOGE(TbeGetName(op).c_str(), "length of out_backprop should be 4 or 5!");
    return GRAPH_FAILED;
  }
  if ((argmax_dims != DIM_SIZE4) && (argmax_dims != DIM_SIZE5)) {
    OP_LOGE(TbeGetName(op).c_str(), "length of argmax should be 4 or 5!");
    return GRAPH_FAILED;
  }

  std::string data_format;
  if (GRAPH_SUCCESS != op.GetAttr("data_format", data_format)) {
    std::string err_msg = GetInputInvalidErrMsg("data_format");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format != "NDHWC" && data_format != "NCDHW") {
    string expected_format_list = ConcatString("NDHWC, NCDHW");
    std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }

  // set data type
  out_desc.SetDataType(out_backprop_type);
  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), std::string("update output[y] desc failed."));
    return GRAPH_FAILED;
  }

  // set  shape
  if ((input_format == FORMAT_NCDHW && data_format != "NCDHW") ||
      (input_format == FORMAT_NDHWC && data_format != "NDHWC")) {
    string expected_format = ConcatString("Format of input must be same with data_format! input_format:", input_format,
                                          ", data_format:", data_format);
    std::string err_msg = OtherErrMsg(expected_format);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
    return GRAPH_FAILED;
  }
  std::vector<int64_t> output_size;
  int64_t n_dim = 0;
  int64_t c_dim = 0;
  int64_t d_dim = 0;
  int64_t h_dim = 0;
  int64_t w_dim = 0;

  if (origin_input_dims == 4) {
    if (data_format == "NCDHW") {
      c_dim = origin_input_desc.GetShape().GetDim(0);
      d_dim = origin_input_desc.GetShape().GetDim(1);
      h_dim = origin_input_desc.GetShape().GetDim(2);
      w_dim = origin_input_desc.GetShape().GetDim(3);
      output_size.push_back(c_dim);
      output_size.push_back(d_dim);
      output_size.push_back(h_dim);
      output_size.push_back(w_dim);
    } else {
      d_dim = origin_input_desc.GetShape().GetDim(0);
      h_dim = origin_input_desc.GetShape().GetDim(1);
      w_dim = origin_input_desc.GetShape().GetDim(2);
      c_dim = origin_input_desc.GetShape().GetDim(3);
      output_size.push_back(d_dim);
      output_size.push_back(h_dim);
      output_size.push_back(w_dim);
      output_size.push_back(c_dim);
    }
  } else {
    if (data_format == "NCDHW") {
      n_dim = origin_input_desc.GetShape().GetDim(0);
      c_dim = origin_input_desc.GetShape().GetDim(1);
      d_dim = origin_input_desc.GetShape().GetDim(2);
      h_dim = origin_input_desc.GetShape().GetDim(3);
      w_dim = origin_input_desc.GetShape().GetDim(4);
      output_size.push_back(n_dim);
      output_size.push_back(c_dim);
      output_size.push_back(d_dim);
      output_size.push_back(h_dim);
      output_size.push_back(w_dim);
    } else {
      n_dim = origin_input_desc.GetShape().GetDim(0);
      d_dim = origin_input_desc.GetShape().GetDim(1);
      h_dim = origin_input_desc.GetShape().GetDim(2);
      w_dim = origin_input_desc.GetShape().GetDim(3);
      c_dim = origin_input_desc.GetShape().GetDim(4);
      output_size.push_back(n_dim);
      output_size.push_back(d_dim);
      output_size.push_back(h_dim);
      output_size.push_back(w_dim);
      output_size.push_back(c_dim);
    }
  }
  out_desc.SetShape(ge::Shape(output_size));
  out_desc.SetFormat(input_format);

  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Fail to update output y!");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(FractionalMaxPool3DGradWithFixedKsize, FractionalMaxPool3DGradWithFixedKsizeVerify) {
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(FractionalMaxPool3DGradWithFixedKsize, FractionalMaxPool3DGradWithFixedKsizeInferShape);
CUST_VERIFY_FUNC_REG(FractionalMaxPool3DGradWithFixedKsize, FractionalMaxPool3DGradWithFixedKsizeVerify);
// -----------------FractionalMaxPool3DGradWithFixedKsize end----------------

// ----------------MaxPool-------------------
static void UpdateDimAndRange(const int64_t &ksize, const int64_t &strides, int64_t &dim_size,
                              std::pair<int64_t, int64_t> &dim_range) {
  if (dim_size != -1) {
    int64_t output_dim_size = (dim_size - ksize + strides) / strides;
    dim_range = std::pair<int64_t, int64_t>{output_dim_size, output_dim_size};
    dim_size = output_dim_size;
  } else {
    int64_t first_range = dim_range.first == 1 ? 1 : (dim_range.first - ksize + strides) / strides;
    int64_t second_range = dim_range.second == -1 ? -1 : (dim_range.second - ksize + strides) / strides;
    dim_range = std::pair<int64_t, int64_t>{first_range, second_range};
  }
}

IMPLEMT_INFERFUNC(MaxPool, MaxPoolInferShape) {
  auto op_info = OpDescUtils::GetOpDescFromOperator(op);
  auto input_desc = op_info->MutableInputDesc(0);
  auto input_shape = input_desc->MutableShape();
  auto input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(input_desc->GetFormat()));
  auto input_dtype = input_desc->GetDataType();
  auto output_desc = op_info->MutableOutputDesc(0);
  static constexpr size_t attr_size = 4;
  output_desc->SetDataType(input_dtype);
  // get input ksize
  std::vector<int32_t> ksize;
  if (GRAPH_SUCCESS != op.GetAttr("ksize", ksize) || ksize.size() != attr_size) {
    std::string err_msg = GetInputInvalidErrMsg("ksize");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  // get input strides
  std::vector<int32_t> strides;
  if (GRAPH_SUCCESS != op.GetAttr("strides", strides) || strides.size() != attr_size) {
    std::string err_msg = GetInputInvalidErrMsg("strides");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  // get input data_format
  std::string data_format;
  if (GRAPH_SUCCESS != op.GetAttr("data_format", data_format)) {
    std::string err_msg = GetInputInvalidErrMsg("data_format");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  // get input padding
  std::string padding;
  if (GRAPH_SUCCESS != op.GetAttr("padding", padding)) {
    std::string err_msg = GetInputInvalidErrMsg("padding");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  std::vector<int64_t> input_dims = input_shape.GetDims();
  std::vector<std::pair<int64_t, int64_t>> input_range;

  // dynamic case, input shape is -2, output is [-1, -1, -1, -1], only support NHWC or NCHW
  if (IsUnknownRankShape(input_dims)) {
    OP_LOGW(TbeGetName(op).c_str(), "the input os unknown rank, will set the input [-1, -1, -1, -1].");
    input_dims = {-1, -1, -1, -1};
  } else {
    input_desc->GetShapeRange(input_range);
  }
  MakeUpShapeRange(input_dims, input_range);

  // set output shape
  std::vector<int64_t> output_dims;
  std::vector<std::pair<int64_t, int64_t>> output_range;

  auto input_h_dim = input_format == FORMAT_NHWC ? 1 : 2;
  auto input_w_dim = input_format == FORMAT_NHWC ? 2 : 3;
  auto strides_h_dim = data_format == "NHWC" ? 1 : 2;
  auto strides_w_dim = data_format == "NHWC" ? 2 : 3;
  if ((strides[strides_h_dim] == 0) || (strides[strides_w_dim] == 0)) {
    std::string err_msg = GetInputInvalidErrMsg("padding");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  if (padding != "VALID") {
    ksize[strides_h_dim] = 1;
    ksize[strides_w_dim] = 1;
  }

  // set ksize for global max pool
  bool unknowRank = IsUnknownRankShape(input_dims);
  if (!unknowRank) {
    if (ksize[input_h_dim] == -1 && ksize[input_w_dim] == -1) {
      ksize[input_h_dim] = input_dims[input_h_dim];
      ksize[input_w_dim] = input_dims[input_w_dim];
      op.SetAttr("ksize", ksize);
    }
  }

  for (size_t i = 0; i < input_dims.size(); i++) {
    int64_t dim_size = input_dims[i];
    auto dim_range = input_range[i];
    if (static_cast<int64_t>(i) == input_h_dim) {
      UpdateDimAndRange(ksize[strides_h_dim], strides[strides_h_dim], dim_size, dim_range);
    } else if (static_cast<int64_t>(i) == input_w_dim) {
      UpdateDimAndRange(ksize[strides_w_dim], strides[strides_w_dim], dim_size, dim_range);
    }
    output_dims.push_back(dim_size);
    output_range.push_back(dim_range);
  }

  output_desc->SetShape(GeShape(output_dims));
  output_desc->SetShapeRange(output_range);
  return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(MaxPool, MaxPoolVerify) {
  // check ksize
  std::vector<int32_t> ksize;
  if (GRAPH_SUCCESS != op.GetAttr("ksize", ksize)) {
    std::string err_msg = GetInputInvalidErrMsg("ksize");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  if (ksize.size() != 4) {
    std::string err_msg = GetAttrSizeErrMsg("ksize", ConcatString(ksize.size()), ConcatString(4));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  // check strides
  std::vector<int32_t> strides;
  if (GRAPH_SUCCESS != op.GetAttr("strides", strides)) {
    std::string err_msg = GetInputInvalidErrMsg("strides");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  if (strides.size() != 4) {
    std::string err_msg = GetAttrSizeErrMsg("strides", ConcatString(strides.size()), ConcatString(4));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  // check data_format
  std::string data_format;
  if (GRAPH_SUCCESS != op.GetAttr("data_format", data_format)) {
    std::string err_msg = GetInputInvalidErrMsg("data_format");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format != "NHWC" && data_format != "NCHW" && data_format != "NC1HWC0") {
    string expected_format_list = ConcatString("NHWC, NCHW, NC1HWC0");
    std::string err_msg = GetInputFormatNotSupportErrMsg("data_format", expected_format_list, data_format);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  if (data_format == "NHWC") {
    if ((ksize[0] != 1) || (ksize[3] != 1) || (strides[0] != 1) || (strides[3] != 1)) {
      std::string err_msg = OtherErrMsg("Pooling across width/height and other ksize dimension should be one");
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
      return GRAPH_FAILED;
    }
  }
  if ((data_format == "NCHW") || (data_format == "NC1HWC0")) {
    if ((ksize[0] != 1) || (ksize[1] != 1) || (strides[0] != 1) || (strides[1] != 1)) {
      string err_msg =
        ConcatString("Pooling across width/height and other ksize dimension should be one, ksize[0]:", ksize[0],
                     ", ksize[1]:", ksize[0], ", strides[0]:", strides[1], ", strides[1]:", strides[1]);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
      return GRAPH_FAILED;
    }
  }
  // check padding
  std::string padding;
  if (GRAPH_SUCCESS != op.GetAttr("padding", padding)) {
    std::string err_msg = GetInputInvalidErrMsg("padding");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  if (padding != "SAME" && padding != "VALID") {
    string expected_format_list = ConcatString("SAME or VALID");
    std::string err_msg = GetAttrValueErrMsg("padding", padding, expected_format_list);
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}
INFER_FUNC_REG(MaxPool, MaxPoolInferShape);
VERIFY_FUNC_REG(MaxPool, MaxPoolVerify);
// ----------------MaxPool END-------------------

// ---------------------------------FractionalMaxPoolWithFixedKsize start-------------------------------------------
CUST_IMPLEMT_INFERFUNC(FractionalMaxPoolWithFixedKsize, FractionalMaxPoolWithFixedKsizeInfer) {
  TensorDesc input_x = op.GetInputDescByName("x");
  DataType input_x_dtype = input_x.GetDataType();
  std::vector<int64_t> input_x_dims = input_x.GetShape().GetDims();
  if (input_x_dims.size() != 4) {
    OP_LOGE(TbeGetName(op).c_str(), "Dim of input x must be 4.");
    return GRAPH_FAILED;
  }
  int64_t output_dim_H;
  int64_t output_dim_W;
  std::vector<int64_t> output_shape_list;
  if (ge::GRAPH_SUCCESS == op.GetAttr("output_shape", output_shape_list)) {
    if (output_shape_list.size() == 1) {
      output_dim_H = output_shape_list[0];
      output_dim_W = output_shape_list[0];
    } else if (output_shape_list.size() == 2) {
      output_dim_H = output_shape_list[0];
      output_dim_W = output_shape_list[1];
    } else {
      OP_LOGE(TbeGetName(op).c_str(), "The length of output_shape must be 1 or 2.");
      return GRAPH_FAILED;
    }
  } else {
    OP_LOGE(TbeGetName(op).c_str(), "GetOpAttr output_shape failed!");
    return GRAPH_FAILED;
  }

  std::vector<int64_t> output_y_dims;
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format == "NCHW") {
      output_y_dims.push_back(input_x_dims[0]);
      output_y_dims.push_back(input_x_dims[1]);
      output_y_dims.push_back(output_dim_H);
      output_y_dims.push_back(output_dim_W);
    } else {
      std::string expected_format_list = ConcatString("NCHW");
      std::string err_msg =
        GetInputFormatNotSupportErrMsg("data_format", expected_format_list, ConcatString(data_format));
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  } else {
    OP_LOGE(TbeGetName(op).c_str(), "GetOpAttr data_format failed!");
    return GRAPH_FAILED;
  }
  Shape output_dims(output_y_dims);

  TensorDesc output_y = op.GetOutputDescByName("y");
  output_y.SetDataType(input_x_dtype);
  output_y.SetFormat(ge::FORMAT_NCHW);
  output_y.SetShape(output_dims);
  (void)op.UpdateOutputDesc("y", output_y);

  TensorDesc output_argmax = op.GetOutputDescByName("argmax");
  output_argmax.SetDataType(DT_INT64);
  output_argmax.SetFormat(ge::FORMAT_ND);
  output_argmax.SetShape(output_dims);
  (void)op.UpdateOutputDesc("argmax", output_argmax);

  return GRAPH_SUCCESS;
}

CUST_INFER_FUNC_REG(FractionalMaxPoolWithFixedKsize, FractionalMaxPoolWithFixedKsizeInfer);
// ----------------------FractionalMaxPoolWithFixedKsize end------------------

// ----------------FractionalMaxPoolGradWithFixedKsize start---------------------
CUST_IMPLEMT_INFERFUNC(FractionalMaxPoolGradWithFixedKsize, FractionalMaxPoolGradWithFixedKsizeInfer) {
  std::string data_format;
  if (ge::GRAPH_SUCCESS == op.GetAttr("data_format", data_format)) {
    if (data_format.compare("NCHW") != 0) {
      std::string expected_format_list = ConcatString("NCHW");
      std::string err_msg =
        GetInputFormatNotSupportErrMsg("data_format", expected_format_list, ConcatString(data_format));
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op).c_str(), err_msg);
      return GRAPH_FAILED;
    }
  } else {
    OP_LOGE(TbeGetName(op).c_str(), "GetOpAttr data_format failed!");
    return GRAPH_FAILED;
  }

  TensorDesc orig_input_desc = op.GetInputDescByName("origin_input");
  std::vector<int64_t> orig_input_dims = orig_input_desc.GetShape().GetDims();
  if (orig_input_dims.size() != 4) {
    OP_LOGE(TbeGetName(op).c_str(), "Dim of input[origin_input] must be 4.");
    return GRAPH_FAILED;
  }
  Format orig_input_format = orig_input_desc.GetFormat();
  if (orig_input_format != FORMAT_NCHW) {
    OP_LOGE(TbeGetName(op).c_str(), "The data_format of input[origin_input] must be NCHW.");
    return GRAPH_FAILED;
  }
  Shape y_dims(orig_input_dims);

  TensorDesc out_backprop_desc = op.GetInputDescByName("out_backprop");
  Format out_backprop_format = out_backprop_desc.GetFormat();
  if (out_backprop_format != FORMAT_NCHW) {
    OP_LOGE(TbeGetName(op).c_str(), "The data_format of input[out_backprop] must be NCHW.");
    return GRAPH_FAILED;
  }
  DataType out_backprop_dtype = out_backprop_desc.GetDataType();

  TensorDesc y_desc = op.GetOutputDescByName("y");
  y_desc.SetDataType(out_backprop_dtype);
  y_desc.SetFormat(FORMAT_NCHW);
  y_desc.SetShape(y_dims);
  (void)op.UpdateOutputDesc("y", y_desc);

  return GRAPH_SUCCESS;
}

CUST_INFER_FUNC_REG(FractionalMaxPoolGradWithFixedKsize, FractionalMaxPoolGradWithFixedKsizeInfer);
// -----------------FractionalMaxPoolGradWithFixedKsize end------------------
}  // namespace ge