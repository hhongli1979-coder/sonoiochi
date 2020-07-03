/**
 * Copyright 2019 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "graphdef_transform.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/tools/common/op_utils.h"
#include "mindspore/lite/tools/converter/converter_flags.h"
#include <iostream>
//#include "mindspore/lite/tools/converter/optimizer/fusion/conv_bn_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/conv_scale_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/conv_relu_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/conv_relu6_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/conv_biasadd_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/matmul_biasadd_fusion_pass.h"
#include "mindspore/lite/tools/converter/optimizer/fusion/format_trans_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/quant_cast_fusion_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/fusion/batchnorm_fold_fusion_pass.h"
//
//#include "mindspore/lite/tools/converter/optimizer/const_fold/add_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/cast_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/concat_v2_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/expand_dims_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/mul_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/range_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/reshape_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/rsqrt_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/shape_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/slice_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/stack_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/strided_slice_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/sub_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/tile_const_fold_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/const_fold/transpose_const_fold_pass.h"
//
#include "mindspore/lite/tools/converter/optimizer/node/weight_format_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/tf_format_trans_pass.h"
#include "mindspore/lite/tools/converter/optimizer/graph/format_trans_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/format_trans_quant_param_fill_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/dtype_trans_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/model_input_format_preprocess_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/onnx_unused_node_remove_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/onnx_unused_quant_param_remove_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/onnx_bn_node_output_reduce_pass.h"
//#include "mindspore/lite/tools/converter/optimizer/graph/onnx_unquant_node_quant_param_fill_pass.h"
#include "mindspore/lite/tools/converter/optimizer/graph/isolated_node_remove_pass.h"
#include "mindspore/lite/tools/converter/optimizer/graph/unused_node_remove_pass.h"
#include "mindspore/lite/tools/converter/optimizer/graph/format_fullop_trans_pass.h"
#include "mindspore/lite/tools/converter/optimizer/graph/topological_sort_pass.h"
//#include "aware_quantizer.h"
//#include "weight_quantizer.h"
//#include "post_training.h"

#include "converter.h"

using std::string;
namespace mindspore {
namespace lite {
GraphDefTransform::GraphDefTransform() = default;

GraphDefTransform::~GraphDefTransform() = default;

void GraphDefTransform::SetGraphDef(mindspore::lite::GraphDefT *_dstDef) { graphDefT = _dstDef; }

// void GraphDefTransform::CreateQuantizer(const converter::Flags *flags) {
//  auto type = flags->quantType;
//  switch (type) {
//    case QuantType::QuantType_AwareTrainning: {
//      MS_LOG(ERROR) << "create AwareTrainningQuantizer!";
//      mQuantizer.reset(new AwareQuantizer(graphDefT, flags->inputInferenceTypeIn, flags->stdDev, flags->mean));
//      break;
//    }
//    case QuantType::QuantType_WeightQuant: {
//      MS_LOGI("create WeightQuantizer!");
//      mQuantizer.reset(new WeightQuantizer(graphDefT, flags->quantSize));
//      break;
//    }
//    case QuantType_PostTraining: {
//      MS_LOGI("create PostTrainningQuantizer!");
//      mQuantizer.reset(new PostTrainingQuantizer(graphDefT, flags->configFile));
//      break;
//    }
//    case QuantType::QuantType_QUANT_NONE:
//      MS_LOGD("Not do quantization for model!");
//      break;
//    default:
//      MS_LOGI("will support quantizer type %s in the future!", flags->quantTypeIn.c_str());
//      break;
//  }
//}

int GraphDefTransform::Transform(const converter::Flags &ctx) {
  STATUS status;
  //  // onnx quant dequant transpose node remove, bn node output tensor reduce to one
  //  if (ctx.fmk == FmkType_ONNX) {
  //    Optimizer onnxModelOptimizer;
  //    if (ctx.quantType == QuantType_AwareTrainning) {
  //      onnxModelOptimizer.AddPass(new (std::nothrow) OnnxUnQuantNodeQuantParamFillPass());
  //      onnxModelOptimizer.AddPass(new (std::nothrow) OnnxBNNodeOutputReducePass());
  //      onnxModelOptimizer.AddPass(new (std::nothrow) OnnxUnusedNodeRemovePass());
  //      onnxModelOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
  //    } else {
  //      onnxModelOptimizer.AddPass(new (std::nothrow) OnnxUnusedQuantParamRemovePass());
  //    }
  //    status = onnxModelOptimizer.Run(graphDefT);
  //    if (status != RET_OK) {
  //      MS_LOG(ERROR)<< "Run onnxQuantModelOptimizer graphPasses Failed";
  //      return status;
  //    }
  //  }
  //  // fusion batchNormFold for mindspore
  //  if (ctx.fmk == FmkType_MS && ctx.quantType == QuantType_AwareTrainning) {
  //    Optimizer bnFoldFusionOptimizer;
  //    bnFoldFusionOptimizer.AddPass(new (std::nothrow) BatchNormFoldFusionPass());
  //    bnFoldFusionOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
  //    status = bnFoldFusionOptimizer.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR)<<"Run bnFoldFusionOptimizer graphPasses Failed";
  //      return status;
  //    }
  //  }
  //  // fusion matmul and biasadd for tf-awareing-quant
  //  if ((ctx.fmk == FmkType_TF && ctx.quantType == QuantType_AwareTrainning) ||
  //      (ctx.fmk == FmkType_TFLITE && ctx.quantType == QuantType_AwareTrainning)) {
  //    Optimizer matmulFusionOptimizer;
  //    matmulFusionOptimizer.AddPass(new (std::nothrow) MatMulBiasAddFusionPass());
  //    matmulFusionOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
  //    status = matmulFusionOptimizer.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR)<<"Run matmulFusionOptimizer graphPasses Failed";
  //      return status;
  //    }
  //  }
  //  // constant folding
  //  {
  //    Optimizer topologicalSortOptimizer;
  //    topologicalSortOptimizer.AddPass(new (std::nothrow) TopologicalSortPass());
  //    status = topologicalSortOptimizer.Run(graphDefT);
  //    if (status != RET_OK) {
  //      MS_LOG(ERROR)<<"Run topologicalSortOptimizer graphPasses Failed";
  //      return status;
  //    }
  //    Optimizer constFoldOptimizer;
  //    constFoldOptimizer.AddPass(new (std::nothrow) AddConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) CastConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) ConcatV2ConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) ExpandDimsConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) MulConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) RangeConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) ReshapeConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) RsqrtConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) ShapeConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) SliceConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) StackConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) StridedSliceConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) SubConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) TileConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) TransposeConstFoldPass());
  //    constFoldOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
  //    status = constFoldOptimizer.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR) << "Run constFoldOptimizer graphPasses Failed";
  //      return status;
  //    }
  //  }
  //
  //  if (mQuantizer != nullptr) {
  //    status = mQuantizer->RemoveFakeQuant();
  //    if (status != RET_OK) {
  //      MS_LOG(ERROR) << "RemoveFakeQuant failed!";
  //      return status;
  //    }
  //  }

  // convert the format of graph input tensors to NCHW, and change that dims, for caffe
  //  if (ctx.formatTrans && ctx.fmk == FmkType_CAFFE) {
  //    Optimizer modelInputFormatPreProcess;
  //    modelInputFormatPreProcess.AddPass(new (std::nothrow) ModelInputFormatPreProcessPass());
  //    status = modelInputFormatPreProcess.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR) << "Run modelFormatPreProcess graphPasses Failed";
  //      return status;
  //    }
  //  }

  // weight format trans
  if (ctx.formatTrans) {
    Optimizer weightFormatOptimizer;
    auto weightFormatPass = new (std::nothrow) WeightFormatPass();
    if (weightFormatPass == nullptr) {
      MS_LOG(ERROR) << "new weightFormatPass failed";
      return RET_ERROR;
    }
    //    weightFormatPass->SetQuantType(ctx.quantType);
    weightFormatPass->SetFmkType(ctx.fmk);
    weightFormatOptimizer.AddPass(weightFormatPass);
    status = weightFormatOptimizer.Run(graphDefT);
    if (status != RET_OK && status != RET_NO_CHANGE) {
      MS_LOG(ERROR) << "Run weightFormatOptimizer graphPasses Failed";
      return status;
    }
  }
  //  // fusion
  //  {
  //    Optimizer fusionOptimizer;
  //    fusionOptimizer.AddPass(new (std::nothrow) ConvBiasAddFusionPass());
  //    fusionOptimizer.AddPass(new (std::nothrow) ConvBNFusionPass());
  //    fusionOptimizer.AddPass(new (std::nothrow) ConvScaleFusionPass());
  //    fusionOptimizer.AddPass(new (std::nothrow) ConvReluFusionPass());
  //    fusionOptimizer.AddPass(new (std::nothrow) ConvRelu6FusionPass());
  //    fusionOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
  //    status = fusionOptimizer.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR) << "Run fusionOptimizer graphPasses Failed";
  //      return status;
  //    }
  //  }
  // format transform
  if (ctx.formatTrans) {
    Optimizer formatTransOptimizer;
#ifndef FORMAT_TRANS
    auto formatTransPass = new (std::nothrow) FormatTransPass();
    if (formatTransPass == nullptr) {
      MS_LOG(ERROR) << "new formatTransPass failed";
      return RET_ERROR;
    }
    //    formatTransPass->SetQuantType(ctx.quantType);
    formatTransPass->SetFmk(ctx.fmk);
    formatTransOptimizer.AddPass(formatTransPass);
#else
//    if (ctx.fmk == FmkType_TF || ctx.fmk == FmkType_TFLITE) {
//      auto formatTransPass = new (std::nothrow) TFFormatTransPass();
//      if (formatTransPass == nullptr) {
//        MS_LOG(ERROR) << "new TFformatTransPass failed";
//        return RET_ERROR;
//      }
//      formatTransOptimizer.AddPass(formatTransPass);
//    }
#endif
    formatTransOptimizer.AddPass(new (std::nothrow) FormatTransFusionPass());
    formatTransOptimizer.AddPass(new (std::nothrow) FormatFullOpPass());
    formatTransOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
    //    if (ctx.quantType == QuantType_AwareTrainning) {
    //      formatTransOptimizer.AddPass(new (std::nothrow) FormatTransNodeQuantParamFillPass());
    //    }
    status = formatTransOptimizer.Run(graphDefT);
    if (status != RET_OK && status != RET_NO_CHANGE) {
      MS_LOG(ERROR) << "Run formatTransOptimizer graphPasses Failed";
      return status;
    }
  }
  // generate and infer quant parameters
  //  if (mQuantizer != nullptr) {
  //    Optimizer topologicalOptimizer;
  //    topologicalOptimizer.AddPass(new (std::nothrow) TopologicalSortPass());
  //    status = topologicalOptimizer.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR)<< "Run topologicalOptimizer graphPasses Failed";
  //      return status;
  //    }
  //
  //    if (!(this->graphDefT->subgraphs.front()->nodes.front()->fmkType == FmkType_TFLITE &&
  //          this->graphDefT->subgraphs.front()->nodes.front()->quantType == QuantType_AwareTrainning)) {
  //      status = mQuantizer->GenerateQuantParam();
  //      if (status != RET_OK) {
  //        MS_LOG(ERROR) << "GenerateQuantParam failed!";
  //        return status;
  //      }
  //    }
  //  }
  //  // do quantization
  //  if (mQuantizer != nullptr) {
  //    status = mQuantizer->DoQuantize();
  //    if (status != RET_OK) {
  //      MS_LOG(ERROR) << "DoQuantize failed!";
  //      return status;
  //    }
  //  }

  //  // insert quantNode and deQuantNode
  //  if (ctx.quantType == QuantType_AwareTrainning) {
  //    Optimizer quantNodeOptimizer;
  //    auto dTypeTransPass = new (std::nothrow) DTypeTransPass();
  //    if (dTypeTransPass == nullptr) {
  //      MS_LOG(ERROR) << "new dTypeTransPass failed";
  //      return RET_ERROR;
  //    }
  //    dTypeTransPass->SetInputDataDType(ctx.inputInferenceType);
  //    quantNodeOptimizer.AddPass(dTypeTransPass);
  //    quantNodeOptimizer.AddPass(new (std::nothrow) QuantCastFusionPass());
  //    quantNodeOptimizer.AddPass(new (std::nothrow) IsolatedNodeRemovePass());
  //    status = quantNodeOptimizer.Run(graphDefT);
  //    if (status != RET_OK && status != RET_NO_CHANGE) {
  //      MS_LOG(ERROR) << "Run quantNodeOptimizer graphPasses Failed";
  //      return status;
  //    }
  //  }
  {
    Optimizer unusedOpRemoveOptimizer;
    unusedOpRemoveOptimizer.AddPass(new UnusedNodeRemovePass());
    unusedOpRemoveOptimizer.AddPass(new IsolatedNodeRemovePass());
    status = unusedOpRemoveOptimizer.Run(graphDefT);
    if (status != RET_OK && status != RET_NO_CHANGE) {
      MS_LOG(ERROR) << "Run unusedOpRemoveOptimizer graphPasses Failed";
      return status;
    }
  }
  // topological sorting
  {
    Optimizer topologicalOptimizer;
    topologicalOptimizer.AddPass(new (std::nothrow) TopologicalSortPass());
    status = topologicalOptimizer.Run(graphDefT);
    if (status != RET_OK && status != RET_NO_CHANGE) {
      MS_LOG(ERROR) << "Run topologicalOptimizer graphPasses Failed";
      return status;
    }
  }
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
