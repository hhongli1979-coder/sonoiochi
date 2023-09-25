/*
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "custom_op_proto/cust_nonlinear_func_ops.h"
#include "register/op_impl_registry.h"
#include "utils/util.h"
#include "utils/common_shape_fns.h"

namespace ge {
// ----------------Glu Begin------------------------
IMPLEMT_COMMON_INFERFUNC(GluInferShape) {
  auto opname = TbeGetName(op).c_str();
  Shape x_shape = op.GetInputDescByName("x").GetShape();
  DataType x_dtype = op.GetInputDescByName("x").GetDataType();
  Format x_format = op.GetInputDescByName("x").GetFormat();

  int64_t split_dim;
  if (op.GetAttr("axis", split_dim) == GRAPH_FAILED) {
    split_dim = -1;
  }

  int64_t dim_num = x_shape.GetDimNum();
  if ((split_dim < -dim_num) || (split_dim >= dim_num)) {
    OP_LOGE(opname, "The value of the attribute axis is out of range.");
    return GRAPH_FAILED;
  }
  if (split_dim < 0) {
    split_dim += dim_num;
  }
  int64_t split_dim_value = x_shape.GetDim(split_dim);
  if (split_dim_value % 2 != 0) {
    OP_LOGE(opname, "The value of thea attribute axis is not even\n");
    return GRAPH_FAILED;
  }
  std::vector<int64_t> dim_vector = x_shape.GetDims();
  dim_vector[split_dim] = split_dim_value / 2;

  Shape output_shape(dim_vector);
  TensorDesc td = op.GetOutputDescByName("y");
  td.SetShape(output_shape);
  td.SetDataType(x_dtype);
  td.SetFormat(x_format);
  op.UpdateOutputDesc("y", td);

  return GRAPH_SUCCESS;
}
CUST_COMMON_INFER_FUNC_REG(Glu, GluInferShape);
// ----------------Glu END---------------------------------

// ------------------GluGrad Begin--------------------
IMPLEMT_COMMON_INFERFUNC(GluGradInferShape) {
  TensorDesc x = op.GetInputDescByName("x");
  Shape x_shape = x.GetShape();
  std::vector<int64_t> dim_vector = x_shape.GetDims();
  Shape output_shape(dim_vector);
  TensorDesc out = op.GetOutputDescByName("y");
  out.SetShape(output_shape);
  op.UpdateOutputDesc("y", out);
  out.SetDataType(op.GetInputDescByName("x").GetDataType());
  if (op.UpdateOutputDesc("y", out) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_VERIFIER(GluGrad, GluGradVerify) {
  DataType input_type_grad = op.GetInputDescByName("grads").GetDataType();
  DataType input_type_x = op.GetInputDescByName("x").GetDataType();
  if (input_type_grad != input_type_x) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(GluGrad, GluGradInferShape);
CUST_VERIFY_FUNC_REG(GluGrad, GluGradVerify);
// ------------------GluGrad END--------------------
}  //  namespace ge