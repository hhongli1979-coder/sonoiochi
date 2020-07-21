/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_PREDICT_TF_FORMAT_TRANS_PASS_H
#define MINDSPORE_PREDICT_TF_FORMAT_TRANS_PASS_H

#include "mindspore/lite/tools/converter/optimizer.h"
#include "converter/common/graph_util.h"
#include "converter/common/node_util.h"
#include "converter/common/converter_op_utils.h"
#include "utils/log_adapter.h"
#include "common/common.h"
#include "common/utils.h"
namespace mindspore {
namespace lite {
template <typename T>
T Transform(T axis) {
  T raxis;
  switch (axis) {
    case 1:
      raxis = 2;
      break;
    case 2:
      raxis = 3;
      break;
    case 3:
      raxis = 1;
      break;
    case -1:
      raxis = 1;
      break;
    default:
      raxis = axis;
      break;
  }
  return raxis;
}

class TransformAxisBase {
 public:
  TransformAxisBase() = default;

  virtual ~TransformAxisBase() = default;

  virtual void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) = 0;

 protected:
  template <typename T>
  void TransformVector(std::vector<T> &vec) {
    auto channelDim = vec.at(3);
    vec.erase(vec.end() - 1);
    vec.insert(vec.begin() + 1, channelDim);
  }
};

template <typename OPTYPE, typename DT>
class TransformAxis : public TransformAxisBase {
 public:
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    if (opDefT == nullptr) {
      return;
    }
    if (opDefT->fmkType != FmkType_TF) {
      return;
    }
    auto para = reinterpret_cast<OPTYPE *>(opDefT->attr.value);
    para->axis = Transform<DT>(para->axis);
  }
};

template <typename OPTYPE, typename DT>
class TransformAxisList : public TransformAxisBase {
 public:
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    if (opDefT == nullptr) {
      return;
    }
    if (opDefT->fmkType != FmkType_TF) {
      return;
    }
    auto para = reinterpret_cast<OPTYPE *>(opDefT->attr.value);
    for (auto &axis : para->axis) {
      axis = Transform<DT>(axis);
    }
  }
};

class TransformAxisPadOp : public TransformAxisBase {
 public:
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    if (opDefT == nullptr) {
      return;
    }
    if (opDefT->fmkType != FmkType_TF) {
      return;
    }
    if (opDefT->attr.type != OpT_Pad) {
      return;
    }
    auto para = opDefT->attr.AsPad();
    if (para == nullptr) {
      MS_LOGW("Param of PadOp : %s is nullptr", opDefT->name.c_str());
      return;
    }
    auto &paddings = para->paddings;
    if (paddings.size() != 8) {
      MS_LOGW("Skip PadOp : %s who's paddings is not in shape[4, 2]", opDefT->name.c_str());
      return;
    }
    paddings.insert(paddings.begin() + 2, paddings.at(6));
    paddings.insert(paddings.begin() + 3, paddings.at(8));
    paddings.erase(paddings.end() - 1);
    paddings.erase(paddings.end() - 1);
  }
};

class TransformAxisSliceOp : public TransformAxisBase {
 public:
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    if (opDefT == nullptr) {
      return;
    }
    if (opDefT->fmkType != FmkType_TF) {
      return;
    }
    if (opDefT->attr.type != OpT_Slice) {
      return;
    }
    auto para = opDefT->attr.AsSlice();
    if (para == nullptr) {
      MS_LOGW("Param of SliceOp : %s is nullptr", opDefT->name.c_str());
      return;
    }
    if (para->begin.size() != 4) {
      return;
    }
    TransformVector(para->begin);
    TransformVector(para->size);
  }
};

class TransformAxisReshapeOp : public TransformAxisBase {
 public:
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    if (opDefT == nullptr) {
      return;
    }
    if (opDefT->fmkType != FmkType_TF) {
      return;
    }
    if (opDefT->attr.type != OpT_Reshape) {
      return;
    }
    MS_ASSERT(opDefT->inputIndex.size() == 2);
    MS_ASSERT(subGraph->allTensors.size() > opDefT->inputIndex.back());
    auto &shapeTensor = subGraph->allTensors.at(opDefT->inputIndex.back());
    MS_ASSERT(shapeTensor != nullptr);
    MS_ASSERT(shapeTensor->dims.size() == 1);
    if (shapeTensor->dims.front() == 4) {
      if (shapeTensor->dataType != DataType_DT_INT32) {
        MS_LOGE("Only support int32 dataType in TransformAxisReshapeOp");
        MS_ASSERT(false);
      }
      void *oriShapeData = shapeTensor->data.data();
      auto *shapeData = static_cast<int32_t *>(oriShapeData);
      auto height = shapeData[1];
      auto width = shapeData[2];
      auto channel = shapeData[3];
      shapeData[1] = channel;
      shapeData[2] = height;
      shapeData[3] = width;
    }
    auto para = opDefT->attr.AsReshape();
    if (para == nullptr) {
      MS_LOGW("Param of ReshapeOp : %s is nullptr", opDefT->name.c_str());
      return;
    }
    if (para->shape.size() == 4) {
      TransformVector(para->shape);
    }
  }
};

class TransformAxisStridedSliceOp : public TransformAxisBase {
 public:
  int32_t TransformMask(int32_t mask) {
    uint nMask = (uint32_t(mask) & (1 << 0)) >> 0;
    uint hMask = (uint32_t(mask) & (1 << 1)) >> 1;
    uint wMask = (uint32_t(mask) & (1 << 2)) >> 2;
    uint cMask = (uint32_t(mask) & (1 << 3)) >> 3;
    uint ret = (nMask << 0) | (cMask << 1) | (hMask << 2) | (wMask << 3);
    return int32_t(ret);
  }
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    if (opDefT == nullptr) {
      return;
    }
    if (opDefT->fmkType != FmkType_TF) {
      return;
    }
    if (opDefT->attr.type != OpT_StridedSlice) {
      return;
    }
    auto para = opDefT->attr.AsStridedSlice();
    if (para == nullptr) {
      MS_LOGW("Param of StridedSliceOp : %s is nullptr", opDefT->name.c_str());
      return;
    }
    auto &begin = para->begin;
    if (para->begin.size() != 4) {
      return;
    }
    TransformVector(para->begin);
    TransformVector(para->end);
    TransformVector(para->stride);
    auto beginMask = para->beginMask;
    para->beginMask = TransformMask(para->beginMask);
    para->endMask = TransformMask(para->endMask);
    para->shrinkAxisMask = TransformMask(para->shrinkAxisMask);
    para->ellipsisMask = TransformMask(para->ellipsisMask);
    para->newAxisMask = TransformMask(para->newAxisMask);
  }
};

class TransformAxisStridedSplitOp : public TransformAxisBase {
 public:
  void Run(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) override {
    MS_LOGW("split %s need to transform axis", opDefT->name.c_str());
    return;
  }
};

class TransformAxisRegister {
 public:
  TransformAxisBase *GetTransformAxis(const std::string &opType);
  static TransformAxisRegister *getInstance();
  ~TransformAxisRegister();

 private:
  TransformAxisRegister();
  std::unordered_map<std::string, TransformAxisBase *> _registerMap;
};

enum HasPostNchwFlag { kHas, kHasNot, kNotSet };

class NCHWNode {
 public:
  NCHWNode() = default;
  NCHWNode(NODE_ID name, OpDefT *opDefT) : id(std::move(name)), opDefT(opDefT) {
    if (opDefT != nullptr) {
      UpdateIsConv(GetOpType(*opDefT));
    }
  }
  void UpdateIsConv(const schema::PrimitiveType nodeType) { isNCHW = IsContain(GetNchwOpList(), nodeType); }

 public:
  bool isNCHW = false;
  NODE_ID id;
  OpDefT *opDefT = nullptr;
  std::unordered_set<NCHWNode *> inEdges;
  std::unordered_set<NCHWNode *> outEdges;
  HasPostNchwFlag hasPostNCHWNode = kNotSet;
  bool transformFlag = false;
};

class FindLastNCHWNode {
 public:
  FindLastNCHWNode() = default;
  ~FindLastNCHWNode();
  void AddEdge(std::string dstName, std::string srcName);
  NCHWNode *AddNode(NODE_ID name, OpDefT *opDefT);
  NCHWNode *GetNode(const NODE_ID name);
  std::unordered_set<NCHWNode *> GetInputNode(std::unique_ptr<SubGraphDefT> &subGraph);
  std::unordered_set<NCHWNode *> GetOutputNode();
  bool HasPostNchwNode(NCHWNode *node);
  int FindLastNCHWNodes(std::unique_ptr<SubGraphDefT> &subGraph);
  void AxisTransform(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT);
  int AddTranspostNode(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *src, OpDefT *dst);
  std::unique_ptr<OpDefT> CreateOpDefT(const std::string &name);

 private:
  std::unordered_map<std::string, NCHWNode *> nodesIndex;
  std::vector<NCHWNode *> nodes;
  OpGraphT *opGraphT = nullptr;
};

class TFFormatTransPass : public GraphPass {
 public:
  TFFormatTransPass() : id(0){};

  ~TFFormatTransPass() override = default;

  STATUS Run(GraphDefT *graph) override;

 private:
  STATUS SetInputTensorToNchw(GraphDefT *graph);

 private:
  size_t id;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_FORMAT_TRANS_PASS_H
