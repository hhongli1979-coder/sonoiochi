#include <cstdint> 
#include "schema/model_generated.h"

namespace mindspore::lite {
typedef void *PrimitivePtr;
typedef const void *ConstPrimitivePtr;
typedef void *TensorPtr;
typedef const void *ConstTensorPtr;

struct LiteGraph {
  struct Node {
    std::string name_;
    std::string op_type_; // hnn no use
    int node_type_;       // hnn no use
    PrimitivePtr primitive_ = nullptr;
    std::shared_ptr<void> base_operator_ = nullptr; // hnn no use
    std::vector<uint32_t> input_indices_;
    std::vector<uint32_t> output_indices_;
    int quant_type_;
    int device_type_ = -1; // hnn no use
  };

  struct SubGraph {
    std::string name_;
    std::vector<uint32_t> input_indices_;
    std::vector<uint32_t> output_indices_;
    std::vector<uint32_t> node_indices_;
    std::vector<uint32_t> tensor_indices_; // hnn no use
  };

  std::string name_;
  std::string version_; // hnn no use
  std::vector<uint32_t> input_indices_;
  std::vector<uint32_t> output_indices_;
  std::vector<TensorPtr> all_tensors_;
  std::vector<Node *> all_nodes_;
  std::vector<SubGraph *> sub_graphs_;
#ifdef ENABLE_MODEL_OBF
  std::vector<uint32_t> all_prims_type_;      // hnn no use
  std::vector<uint32_t> all_nodes_stat_;      // hnn no use
  bool model_obfuscated_ = false;             // hnn no use
  std::vector<unsigned char *> deobf_prims_;  // hnn no use
#endif
};

mindspore::schema::PrimitiveType MindIR_Primitive_GetType(ConstPrimitivePtr primitive);
void MindIR_Primitive_Destory(PrimitivePtr *primitive);

// ********** Tensor **********
TensorPtr MindIR_Tensor_Create();
int32_t MindIR_Tensor_GetDataType(ConstTensorPtr tensor);
void MindIR_Tensor_SetDataType(TensorPtr *tensor, int32_t data_type);
std::vector<int32_t> MindIR_Tensor_GetShape(ConstTensorPtr tensor);
void MindIR_Tensor_SetShape(TensorPtr *tensor, std::vector<int32_t> dims);
mindspore::schema::Format MindIR_Tensor_GetFormat(ConstTensorPtr tensor);
void MindIR_Tensor_SetFormat(TensorPtr *tensor, mindspore::schema::Format format);
std::vector<uint8_t> MindIR_Tensor_GetData(ConstTensorPtr tensor);
void MindIR_Tensor_SetData(TensorPtr *tensor, std::vector<uint8_t> data);
std::string MindIR_Tensor_GetName(ConstTensorPtr tensor);
void MindIR_Tensor_SetName(TensorPtr *tensor, std::string name);
std::string MindIR_Tensor_GetQuantParam(ConstTensorPtr tensor, QuantParam quant_param);
void MindIR_Tensor_SetQuantParam(TensorPtr *tensor);

// ********** AddFusion **********
ConstPrimitivePtr MindIR_AddFusion_CreatePrimitive(mindspore::schema::ActivationType act_type);
mindspore::schema::ActivationType MindIR_AddFusion_GetActivationType(ConstPrimitivePtr primitive);
void MindIR_AddFusion_SetActivationType(PrimitivePtr *primitive, mindspore::schema::ActivationType act_type);

// ********** ArgMaxFusion **********
ConstPrimitivePtr MindIR_ArgMaxFusion_CreatePrimitive(int64_t axis, int64_t top_k, bool keep_dims, bool out_max_value);
int64_t MindIR_ArgMaxFusion_GetAxis(ConstPrimitivePtr primitive);
void MindIR_ArgMaxFusion_SetAxis(PrimitivePtr *primitive, int64_t axis);
int64_t MindIR_ArgMaxFusion_GetTopk(ConstPrimitivePtr primitive);
void MindIR_ArgMaxFusion_SetTopk(PrimitivePtr *primitive, int64_t top_k);
bool MindIR_ArgMaxFusion_GetKeepDims(ConstPrimitivePtr primitive);
void MindIR_ArgMaxFusion_SetKeepDims(PrimitivePtr *primitive, bool keep_dims);
bool MindIR_ArgMaxFusion_GetOutMaxValue(ConstPrimitivePtr primitive);
void MindIR_ArgMaxFusion_SetOutMaxValue(PrimitivePtr *primitive, bool out_max_value);

// ********** AvgPoolFusion **********
ConstPrimitivePtr MindIR_AvgPoolFusion_CreatePrimitive(const std::vector<int64_t> &kernel_size, const std::vector<int64_t> &strides,
                                                const std::vector<int64_t> &pad, mindspore::schema::PadMode pad_mode,
                                                mindspore::schema::RoundMode round_mode,
                                                mindspore::schema::Format format, bool global,
                                                mindspore::schema::ActivationType activation_type);
std::vector<int64_t> MindIR_AvgPoolFusion_GetKernelSize(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetKernelSize(PrimitivePtr *primitive, const std::vector<int64_t> &kernel_size);
std::vector<int64_t> MindIR_AvgPoolFusion_GetStrides(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetStrides(PrimitivePtr *primitive, const std::vector<int64_t> &strides);
std::vector<int64_t> MindIR_AvgPoolFusion_GetPad(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetPad(PrimitivePtr *primitive, const std::vector<int64_t> &pad);
mindspore::schema::PadMode MindIR_AvgPoolFusion_GetPadMode(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetPadMode(PrimitivePtr *primitive, mindspore::schema::PadMode pad_mode);
mindspore::schema::RoundMode MindIR_AvgPoolFusion_GetRoundMode(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetRoundMode(PrimitivePtr *primitive, mindspore::schema::RoundMode round_mode);
mindspore::schema::Format MindIR_AvgPoolFusion_GetFormat(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetFormat(PrimitivePtr *primitive, mindspore::schema::Format format);
bool MindIR_AvgPoolFusion_GetGlobal(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetGlobal(PrimitivePtr *primitive, bool global);
mindspore::schema::ActivationType MindIR_AvgPoolFusion_GetActivationType(ConstPrimitivePtr primitive);
void MindIR_AvgPoolFusion_SetActivationType(PrimitivePtr *primitive, mindspore::schema::ActivationType activation_type);


// ********** BatchToSpaceND **********
ConstPrimitivePtr MindIR_BatchToSpaceND_CreatePrimitive(std::vector<int64_t> block_shape, std::vector<std::vector<int64_t>> crops);
std::vector<int64_t> MindIR_BatchToSpaceND_GetBlockShape(ConstPrimitivePtr primitive);
void MindIR_BatchToSpaceND_SetBlockShape(PrimitivePtr *primitive, const std::vector<int64_t> &block_shape);
std::vector<std::vector<int64_t>> MindIR_BatchToSpaceND_GetCrops(ConstPrimitivePtr primitive);
void MindIR_BatchToSpaceND_SetCrops(PrimitivePtr *primitive, const std::vector<std::vector<int64_t>> &crops);

// ********** BiasAdd **********
ConstPrimitivePtr MindIR_BiasAdd_CreatePrimitive(mindspore::schema::Format format);
mindspore::schema::Format MindIR_BiasAdd_GetFormat(ConstPrimitivePtr primitive);
void MindIR_BiasAdd_SetFormat(PrimitivePtr *primitive, mindspore::schema::Format format);

// ********** Cast **********
// struct CastT : public flatbuffers::NativeTable {
//   typedef Cast TableType;
// };

// ********** Concat **********
// struct ConcatT : public flatbuffers::NativeTable {
//   typedef Concat TableType;
//   int64_t axis = 0;
// };

// ********** Conv2DFusion **********
// struct Conv2DFusionT : public flatbuffers::NativeTable {
//   typedef Conv2DFusion TableType;
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
//   std::vector<int64_t> kernel_size{};
//   std::vector<int64_t> stride{};
//   std::vector<int64_t> dilation{};
//   mindspore::schema::PadMode pad_mode = mindspore::schema::PadMode_PAD;
//   std::vector<int64_t> pad_list{};
//   int64_t mode = 0;
//   int64_t group = 0;
//   int64_t in_channel = 0;
//   int64_t out_channel = 0;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** Conv2dTransposeFusion **********
// struct Conv2dTransposeFusionT : public flatbuffers::NativeTable {
//   typedef Conv2dTransposeFusion TableType;
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
//   std::vector<int64_t> kernel_size{};
//   std::vector<int64_t> stride{};
//   std::vector<int64_t> dilation{};
//   mindspore::schema::PadMode pad_mode = mindspore::schema::PadMode_PAD;
//   std::vector<int64_t> pad{};
//   std::vector<int64_t> pad_list{};
//   int64_t mode = 0;
//   int64_t group = 0;
//   int64_t in_channel = 0;
//   int64_t out_channel = 0;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
//   std::vector<int64_t> output_paddings{};
// };

// ********** DivFusion **********
// struct DivFusionT : public flatbuffers::NativeTable {
//   typedef DivFusion TableType;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** Eltwise **********
// struct EltwiseT : public flatbuffers::NativeTable {
//   typedef Eltwise TableType;
//   mindspore::schema::EltwiseMode mode = mindspore::schema::EltwiseMode_PROD;
// };

// ********** ExpandDims **********
// struct ExpandDimsT : public flatbuffers::NativeTable {
//   typedef ExpandDims TableType;
// };

// ********** Fill **********
// struct FillT : public flatbuffers::NativeTable {
//   typedef Fill TableType;
// };

// ********** FullConnection **********
// struct FullConnectionT : public flatbuffers::NativeTable {
//   typedef FullConnection TableType;
//   bool has_bias = false;
//   bool use_axis = false;
//   int64_t axis = 0;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** FusedBatchNorm **********
// struct FusedBatchNormT : public flatbuffers::NativeTable {
//   typedef FusedBatchNorm TableType;
//   float epsilon = 0.0001f;
//   float momentum = 0.9f;
//   int64_t mode = 0;
// };

// ********** Gather **********
// struct GatherT : public flatbuffers::NativeTable {
//   typedef Gather TableType;
// };

// ********** Activation **********
// struct ActivationT : public flatbuffers::NativeTable {
//   typedef Activation TableType;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
//   float alpha = 0.0f;
//   float min_val = 0.0f;
//   float max_val = 0.0f;
//   bool approximate = false;
// };

// ********** LayerNormFusion **********
// struct LayerNormFusionT : public flatbuffers::NativeTable {
//   typedef LayerNormFusion TableType;
//   int64_t begin_norm_axis = 0;
//   float epsilon = 0.00001f;
//   bool elementwise_affine = false;
//   int64_t begin_params_axis = 0;
// };

// ********** LessEqual **********
// struct LessEqualT : public flatbuffers::NativeTable {
//   typedef LessEqual TableType;
// };

// ********** MatMulFusion **********
// struct MatMulFusionT : public flatbuffers::NativeTable {
//   typedef MatMulFusion TableType;
//   bool transpose_a = false;
//   bool transpose_b = false;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** Maximum **********
// struct MaximumT : public flatbuffers::NativeTable {
//   typedef Maximum TableType;
// };

// ********** MaxPoolFusion **********
// struct MaxPoolFusionT : public flatbuffers::NativeTable {
//   typedef MaxPoolFusion TableType;
//   std::vector<int64_t> kernel_size{};
//   std::vector<int64_t> strides{};
//   std::vector<int64_t> pad{};
//   mindspore::schema::PadMode pad_mode = mindspore::schema::PadMode_PAD;
//   mindspore::schema::RoundMode round_mode = mindspore::schema::RoundMode_FLOOR;
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
//   bool global = false;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** MulFusion **********
// struct MulFusionT : public flatbuffers::NativeTable {
//   typedef MulFusion TableType;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** OneHot **********
// struct OneHotT : public flatbuffers::NativeTable {
//   typedef OneHot TableType;
//   int64_t axis = 0;
// };

// ********** PadFusion **********
// struct PadFusionT : public flatbuffers::NativeTable {
//   typedef PadFusion TableType;
//   std::unique_ptr<mindspore::schema::Vec2DT> paddings{};
//   mindspore::schema::PaddingMode padding_mode = mindspore::schema::PaddingMode_CONSTANT;
//   float constant_value = 0.0f;
// };

// ********** PowFusion **********
// struct PowFusionT : public flatbuffers::NativeTable {
//   typedef PowFusion TableType;
//   float scale = 1.0f;
//   float shift = 0.0f;
// };

// ********** PReLUFusion **********
// struct PReLUFusionT : public flatbuffers::NativeTable {
//   typedef PReLUFusion TableType;
//   bool channel_shared = false;
// };

// ********** QuantDTypeCast **********
// struct QuantDTypeCastT : public flatbuffers::NativeTable {
//   typedef QuantDTypeCast TableType;
//   int64_t src_t = 0;
//   int64_t dst_t = 0;
// };

// ********** ReduceFusion **********
// struct ReduceFusionT : public flatbuffers::NativeTable {
//   typedef ReduceFusion TableType;
//   bool keep_dims = false;
//   mindspore::schema::ReduceMode mode = mindspore::schema::ReduceMode_ReduceMean;
//   bool reduce_to_end = false;
//   float coeff = 0.0f;
// };

// ********** Reshape **********
// struct ReshapeT : public flatbuffers::NativeTable {
//   typedef Reshape TableType;
// };

// ********** Resize **********
// struct ResizeT : public flatbuffers::NativeTable {
//   typedef Resize TableType;
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
//   mindspore::schema::ResizeMethod method = mindspore::schema::ResizeMethod_LINEAR;
//   int64_t new_height = 0;
//   int64_t new_width = 0;
//   bool preserve_aspect_ratio = false;
//   mindspore::schema::CoordinateTransformMode coordinate_transform_mode = mindspore::schema::CoordinateTransformMode_ASYMMETRIC;
//   float cubic_coeff = 0.0f;
//   int64_t exclude_outside = 0;
//   float extrapolation_value = 0.0f;
//   mindspore::schema::NearestMode nearest_mode = mindspore::schema::NearestMode_NORMAL;
// };

// ********** Rsqrt **********
// struct RsqrtT : public flatbuffers::NativeTable {
//   typedef Rsqrt TableType;
// };

// ********** ScaleFusion **********
// struct ScaleFusionT : public flatbuffers::NativeTable {
//   typedef ScaleFusion TableType;
//   int64_t axis = 0;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** Shape **********
// struct ShapeT : public flatbuffers::NativeTable {
//   typedef Shape TableType;
// };

// ********** SliceFusion **********
// struct SliceFusionT : public flatbuffers::NativeTable {
//   typedef SliceFusion TableType;
//   std::vector<int64_t> axes{};
// };

// ********** Softmax **********
// struct SoftmaxT : public flatbuffers::NativeTable {
//   typedef Softmax TableType;
//   std::vector<int64_t> axis{};
// };

// ********** SpaceToBatchND **********
// struct SpaceToBatchNDT : public flatbuffers::NativeTable {
//   typedef SpaceToBatchND TableType;
//   std::vector<int64_t> block_shape{};
//   std::unique_ptr<mindspore::schema::Vec2DT> paddings{};
// };

// ********** Split **********
// struct SplitT : public flatbuffers::NativeTable {
//   typedef Split TableType;
//   int64_t output_num = 0;
//   std::vector<int64_t> size_splits{};
//   int64_t axis = 0;
// };

// ********** Sqrt **********
// struct SqrtT : public flatbuffers::NativeTable {
//   typedef Sqrt TableType;
// };

// ********** SquaredDifference **********
// struct SquaredDifferenceT : public flatbuffers::NativeTable {
//   typedef SquaredDifference TableType;
// };

// ********** Squeeze **********
// struct SqueezeT : public flatbuffers::NativeTable {
//   typedef Squeeze TableType;
//   std::vector<int64_t> axis{};
// };

// ********** Stack **********
// struct StackT : public flatbuffers::NativeTable {
//   typedef Stack TableType;
//   int64_t axis = 0;
// };

// ********** StridedSlice **********
// struct StridedSliceT : public flatbuffers::NativeTable {
//   typedef StridedSlice TableType;
//   int64_t begin_mask = 0;
//   int64_t end_mask = 0;
//   int64_t ellipsis_mask = 0;
//   int64_t new_axis_mask = 0;
//   int64_t shrink_axis_mask = 0;
// };

// ********** SubFusion **********
// struct SubFusionT : public flatbuffers::NativeTable {
//   typedef SubFusion TableType;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** TileFusion **********
// struct TileFusionT : public flatbuffers::NativeTable {
//   typedef TileFusion TableType;
//   std::vector<int64_t> dims{};
// };

// ********** TopKFusion **********
// struct TopKFusionT : public flatbuffers::NativeTable {
//   typedef TopKFusion TableType;
//   bool sorted = true;
//   int64_t axis = 0;
//   int64_t largest = 0;
// };

// ********** Transpose **********
// struct TransposeT : public flatbuffers::NativeTable {
//   typedef Transpose TableType;
// };

// ********** Unsqueeze **********
// struct UnsqueezeT : public flatbuffers::NativeTable {
//   typedef Unsqueeze TableType;
//   std::vector<int64_t> axis{};
// };


}  // namespace mindspore::lite
