#include "src/mindir_lite/mindir_lite.h"
#include "schema/model_generated.h"
#include "include/errorcode.h"
#include "src/common/log.h"

namespace mindspore::lite {
// ********** PrimitiveBase **********
mindspore::schema::PrimitiveType MindIR_GetPrimitiveType(const PrimitivePtr prim) {
  return static_cast<const schema::Primitive *>(prim)->value_type();
}

void MindIR_DestoryPrimitive(ConstPrimitivePtr primitive) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
  delete prim;
}

ConstPrimitivePtr MindIR_CreatePrimitiveFromBuilder(flatbuffers::FlatBufferBuilder &fbb) {
  auto buff = reinterpret_cast<uint8_t *>(malloc(fbb.GetSize()));
  if (buff == nullptr) {
    MS_LOG(ERROR) << "malloc buff failed";
    fbb.Clear();
    return nullptr;
  }
  memcpy(buff, fbb.GetBufferPointer(), fbb.GetSize());
  fbb.Clear();
  return static_cast<ConstPrimitivePtr>(flatbuffers::GetRoot<schema::Primitive>(buff));
}

// ********** Tensor **********
// TensorPtr MindIR_Tensor_Create();
// int32_t MindIR_Tensor_GetNodeType();
// void MindIR_Tensor_SetNodeType(int32_t node_type);
// int32_t MindIR_Tensor_GetDataType();
// void MindIR_Tensor_SetDataType(int32_t data_type);
// std::vector<int32_t> MindIR_Tensor_GetDimsType();
// void MindIR_Tensor_SetDimsType(std::vector<int32_t> dims);
// mindspore::schema::Format MindIR_Tensor_GetFormatType();
// void MindIR_Tensor_SetFormatType(mindspore::schema::Format format);
// std::vector<uint8_t> MindIR_Tensor_GetData();
// void MindIR_Tensor_SetData(std::vector<uint8_t> data);
// std::string MindIR_Tensor_GetName();
// void MindIR_Tensor_SetName(std::string name);

// struct TensorT : public flatbuffers::NativeTable {
//   typedef Tensor TableType;
//   int32_t nodeType = 0;
//   int32_t dataType = 0;
//   std::vector<int32_t> dims{};
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
//   int32_t refCount = 0;
//   int32_t offset = 0;
//   std::vector<uint8_t> data{};
//   std::vector<std::unique_ptr<mindspore::schema::QuantParamT>> quantParams{};
//   std::vector<float> quantClusters{};
//   std::string name{};
//   bool enableHuffmanCode = false;
//   mindspore::schema::WeightQunatCompressType weightQunatCompressType = mindspore::schema::WeightQunatCompressType_NONE;
//   std::vector<std::unique_ptr<mindspore::schema::ExternalDataT>> externalData{};
// };

// ********** AddFusion **********
ConstPrimitivePtr MindIR_AddFusion_CreatePrimitive(mindspore::schema::ActivationType act_type) {
  flatbuffers::FlatBufferBuilder fbb;
  auto ops_offset = schema::CreateAddFusion(fbb, act_type);
  auto prim_offset = schema::CreatePrimitive(fbb, schema::PrimitiveType_AddFusion, ops_offset.o);
  fbb.Finish(prim_offset);
  return MindIR_CreatePrimitiveFromBuilder(fbb);
}

void MindIR_AddFusion_ReplacePrimitive(ConstPrimitivePtr *primitive, mindspore::schema::ActivationType act_type) {
  free(const_cast<PrimitivePtr>(*primitive));
  *primitive = MindIR_AddFusion_CreatePrimitive(act_type);
}

mindspore::schema::ActivationType MindIR_AddFusion_GetActivationType(ConstPrimitivePtr primitive) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
  if (prim != nullptr && prim->value_as_AddFusion() != nullptr) {
    return prim->value_as_AddFusion()->activation_type();
  } else {
    return mindspore::schema::ActivationType_NO_ACTIVATION;
  }
}

void MindIR_AddFusion_SetActivationType(ConstPrimitivePtr *primitive, mindspore::schema::ActivationType act_type) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(*primitive);
  if (primitive != nullptr && prim != nullptr && prim->value_as_AddFusion() != nullptr) {
    MindIR_AddFusion_ReplacePrimitive(primitive, act_type);
  }
}

// ********** ArgMaxFusion **********
ConstPrimitivePtr MindIR_ArgMaxFusion_CreatePrimitive(int64_t axis, int64_t top_k, bool keep_dims, bool out_max_value) {
  flatbuffers::FlatBufferBuilder fbb;
  auto ops_offset = schema::CreateArgMaxFusion(fbb, axis, top_k, keep_dims, out_max_value);
  auto prim_offset = schema::CreatePrimitive(fbb, schema::PrimitiveType_ArgMaxFusion, ops_offset.o);
  fbb.Finish(prim_offset);
  return MindIR_CreatePrimitiveFromBuilder(fbb);
}

void MindIR_ArgMaxFusion_ReplacePrimitive(ConstPrimitivePtr *primitive, int64_t axis, int64_t top_k, bool keep_dims, bool out_max_value) {
  free(const_cast<PrimitivePtr>(*primitive));
  *primitive = MindIR_ArgMaxFusion_CreatePrimitive(axis, top_k, keep_dims, out_max_value);
}

int64_t MindIR_ArgMaxFusion_GetAxis(ConstPrimitivePtr primitive) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
  if (prim != nullptr || prim->value_as_ArgMaxFusion() != nullptr) {
    return prim->value_as_ArgMaxFusion()->axis();
  } else {
    return 0;
  }
}

void MindIR_ArgMaxFusion_SetAxis(ConstPrimitivePtr *primitive, int64_t axis) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(*primitive);
  if (primitive != nullptr && prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    MindIR_ArgMaxFusion_ReplacePrimitive(primitive, axis, prim->value_as_ArgMaxFusion()->top_k(),
                    prim->value_as_ArgMaxFusion()->keep_dims(), prim->value_as_ArgMaxFusion()->out_max_value());
  }
}

int64_t MindIR_ArgMaxFusion_GetTopk(ConstPrimitivePtr primitive) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
  if (prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    return prim->value_as_ArgMaxFusion()->top_k();
  } else {
    return 0;
  }
}

void MindIR_ArgMaxFusion_SetTopk(ConstPrimitivePtr *primitive, int64_t top_k) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(*primitive);
  if (primitive != nullptr && prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    MindIR_ArgMaxFusion_ReplacePrimitive(primitive, prim->value_as_ArgMaxFusion()->axis(), top_k,
                    prim->value_as_ArgMaxFusion()->keep_dims(), prim->value_as_ArgMaxFusion()->out_max_value());
  }
}

bool MindIR_ArgMaxFusion_GetKeepDims(ConstPrimitivePtr primitive) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
  if (prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    return prim->value_as_ArgMaxFusion()->keep_dims();
  } else {
    return 0;
  }
}

void MindIR_ArgMaxFusion_SetKeepDims(ConstPrimitivePtr *primitive, bool keep_dims) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(*primitive);
  if (primitive != nullptr && prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    MindIR_ArgMaxFusion_ReplacePrimitive(primitive, prim->value_as_ArgMaxFusion()->axis(), prim->value_as_ArgMaxFusion()->top_k(),
                      keep_dims, prim->value_as_ArgMaxFusion()->out_max_value());
  }
}

bool MindIR_ArgMaxFusion_GetOutMaxValue(ConstPrimitivePtr primitive) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
  if (prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    return prim->value_as_ArgMaxFusion()->out_max_value();
  } else {
    return false;
  }
}

void MindIR_ArgMaxFusion_SetOutMaxValue(ConstPrimitivePtr *primitive, bool out_max_value) {
  auto prim = static_cast<const mindspore::schema::Primitive *>(*primitive);
  if (primitive != nullptr && prim != nullptr && prim->value_as_ArgMaxFusion() != nullptr) {
    MindIR_ArgMaxFusion_ReplacePrimitive(primitive, prim->value_as_ArgMaxFusion()->axis(), prim->value_as_ArgMaxFusion()->top_k(),
                      prim->value_as_ArgMaxFusion()->keep_dims(), out_max_value);
  }
}

// // ********** AvgPoolFusion **********
// ConstPrimitivePtr AvgPoolFusion_CreatePrimitive(std::vector<int64_t> kernel_size, std::vector<int64_t> strides,
//                                                 std::vector<int64_t> pad, mindspore::schema::PadMode pad_mode,
//                                                 mindspore::schema::RoundMode round_mode,
//                                                 mindspore::schema::Format format, bool global,
//                                                 mindspore::schema::ActivationType activation_type) {
//   flatbuffers::FlatBufferBuilder fbb;
//   auto ops_offset = schema::CreateAvgPoolFusion(fbb, fbb.CreateVector<int64_t>(kernel_size), 
//                                                 fbb.CreateVector<int64_t>(strides), fbb.CreateVector<int64_t>(pad),
//                                                 pad_mode, round_mode, format, global, activation_type);
//   auto prim_offset = schema::CreatePrimitive(fbb, schema::PrimitiveType_AvgPoolFusion, ops_offset.o);
//   fbb.Finish(prim_offset);
//   return MindIR_CreatePrimitiveFromBuilder(fbb);
// }

// void AvgPoolFusion_ReplacePrimitive(ConstPrimitivePtr *primitive, std::vector<int64_t> kernel_size, std::vector<int64_t> strides,
//                                                 std::vector<int64_t> pad, mindspore::schema::PadMode pad_mode,
//                                                 mindspore::schema::RoundMode round_mode,
//                                                 mindspore::schema::Format format, bool global,
//                                                 mindspore::schema::ActivationType activation_type) {
//   free(const_cast<PrimitivePtr>(*primitive));
//   *primitive = AvgPoolFusion_CreatePrimitive(fbb.CreateVector<int64_t>(kernel_size), 
//                                                 fbb.CreateVector<int64_t>(strides), fbb.CreateVector<int64_t>(pad),
//                                                 pad_mode, round_mode, format, global, activation_type);
// }

// std::vector<int64_t> AvgPoolFusion_GetKernelSize(ConstPrimitivePtr primitive) {
//   std::vector<int64_t> result;
//   auto prim = static_cast<const mindspore::schema::Primitive *>(primitive);
//   if (prim != nullptr && prim->value_as_AvgPoolFusion() != nullptr) {
//     auto src = prim->value_as_AvgPoolFusion()->kernel_size();
//     // result.resize(src->size());
//     // memcpy(result.data(), src->data(), result.size() * sizeof(int64_t));
//     std::transform(src->begin(), src->end(), result.begin(), [](int64_t size){ return size; });
//   } else {
//     return {};
//   }
// }
// void AvgPoolFusion_SetKernelSize(ConstPrimitivePtr *primitive, std::vector<int64_t> kernel_size) {
//   auto prim = static_cast<const mindspore::schema::Primitive *>(*primitive);
//   if (primitive != nullptr && prim != nullptr && prim->value_as_AvgPoolFusion() != nullptr) {
//     AvgPoolFusion_ReplacePrimitive(primitive, kernel_size, prim->value_as_AvgPoolFusion()->strides(),
//                       prim->value_as_AvgPoolFusion()->pad(), prim->value_as_AvgPoolFusion()->pad_mode(),
//                       prim->value_as_AvgPoolFusion()->round_mode(), prim->value_as_AvgPoolFusion()->format(),
//                       prim->value_as_AvgPoolFusion()->global(), prim->value_as_AvgPoolFusion()->activation_type());
//   }
// }
// std::vector<int64_t> AvgPoolFusion_GetStrides(ConstPrimitivePtr primitive) {

// }
// void AvgPoolFusion_SetStrides(ConstPrimitivePtr *primitive, std::vector<int64_t> strides) {

// }
// std::vector<int64_t> AvgPoolFusion_GetPad(ConstPrimitivePtr primitive) {

// }
// void AvgPoolFusion_SetPad(ConstPrimitivePtr *primitive, std::vector<int64_t> pad) {

// }
// mindspore::schema::PadMode AvgPoolFusion_GetPadMode(ConstPrimitivePtr primitive) {

// }
// void AvgPoolFusion_SetPadMode(ConstPrimitivePtr *primitive, mindspore::schema::PadMode pad_mode) {

// }
// mindspore::schema::RoundMode AvgPoolFusion_GetRoundMode(ConstPrimitivePtr primitive);
// void AvgPoolFusion_SetRoundMode(ConstPrimitivePtr *primitive, mindspore::schema::RoundMode round_mode);
// mindspore::schema::Format AvgPoolFusion_GetFormat(ConstPrimitivePtr primitive);
// void AvgPoolFusion_SetFormat(ConstPrimitivePtr *primitive, mindspore::schema::Format format);
// bool AvgPoolFusion_GetGlobal(ConstPrimitivePtr primitive);
// void AvgPoolFusion_SetGlobal(ConstPrimitivePtr *primitive, bool global);
// mindspore::schema::ActivationType AvgPoolFusion_GetActivationType(ConstPrimitivePtr primitive);
// void AvgPoolFusion_SetActivationType(ConstPrimitivePtr *primitive, mindspore::schema::ActivationType activation_type);

// struct AvgPoolFusionT : public flatbuffers::NativeTable {
//   typedef AvgPoolFusion TableType;
//   std::vector<int64_t> kernel_size{};
//   std::vector<int64_t> strides{};
//   std::vector<int64_t> pad{};
//   mindspore::schema::PadMode pad_mode = mindspore::schema::PadMode_PAD;
//   mindspore::schema::RoundMode round_mode = mindspore::schema::RoundMode_FLOOR;
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
//   bool global = false;
//   mindspore::schema::ActivationType activation_type = mindspore::schema::ActivationType_NO_ACTIVATION;
// };

// ********** BatchToSpaceND **********
// struct BatchToSpaceNDT : public flatbuffers::NativeTable {
//   typedef BatchToSpaceND TableType;
//   std::vector<int64_t> block_shape{};
//   std::unique_ptr<mindspore::schema::Vec2DT> crops{};
// };

// ********** BiasAdd **********
// struct BiasAddT : public flatbuffers::NativeTable {
//   typedef BiasAdd TableType;
//   mindspore::schema::Format format = mindspore::schema::Format_NCHW;
// };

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
