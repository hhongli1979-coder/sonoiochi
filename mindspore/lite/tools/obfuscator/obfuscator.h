/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_OBFUSCATOR_OBFUSCATOR_H
#define MINDSPORE_LITE_TOOLS_OBFUSCATOR_OBFUSCATOR_H

#include <cstdio>
#include <memory>
#include <iostream>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include "schema/inner/obf_metadata_generated.h"
#include "schema/inner/model_generated.h"
#include "src/common/file_utils.h"
#include "src/common/version_manager.h"
#include "primitive/primitive_obfuscator.h"
#include "primitive/conv2d_obfuscator.h"
#include "primitive/pooling_obfuscator.h"
#include "primitive/reshape_obfuscator.h"
#include "primitive/softmax_obfuscator.h"
#include "primitive/add_obfuscator.h"
#include "primitive/mul_obfuscator.h"
#include "primitive/eltwise_obfuscator.h"
#include "primitive/activation_obfuscator.h"
#include "primitive/scale_obfuscator.h"
#include "primitive/prelu_obfuscator.h"
#include "primitive/fullconnection_obfuscator.h"
#include "primitive/concat_obfuscator.h"
#include "primitive/matmul_obfuscator.h"
#include "primitive/transpose_obfuscator.h"
#include "primitive/bias_add_obfuscator.h"
#include "primitive/deconv2d_obfuscator.h"
#include "primitive/fused_batchnorm_obfuscator.h"
#include "primitive/batch_norm_obfuscator.h"
#include "primitive/reduce_fusion_obfuscator.h"
#include "obfuscator_flags.h"
#include "wb_aes/wb_aes_encrypt.h"
#include "src/common/common.h"
#include "tools/common/storage.h"

#ifdef ENABLE_V0
#include "schema/inner/model_v0_generated.h"
#endif

#define RANDOM_PATH "/dev/urandom"
#define MAX_RANDOM_INPUT_NUM 2
#define RANDOM_STR_LEN 6

namespace mindspore {
namespace lite {
class Obfuscator {
 public:
  Obfuscator();
  virtual ~Obfuscator();
  virtual schema::MetaGraphT *ObfuscateMetaGraph(std::unique_ptr<obfuscator::Flags> &flags, char *buf);
  static int VersionVerify(flatbuffers::Verifier *verify);

 private:
  float obfDegree = 0.2;
  uint32_t all_nodes_num;
  uint32_t all_tensors_num;
  std::vector<uint32_t> masking;
  std::vector<std::string> randStrList;
  std::vector<size_t> junkNodesIndexes;
  std::vector<size_t> junkTensorsIndexes;
  std::vector<uint32_t> tensor_indices_mapping;

  std::string GetRandStr(size_t strLen);
  int ReadRandomBytes(unsigned char *buf, size_t len);
  int ReMappingMetaGraphIndices(std::unique_ptr<schema::MetaGraphT> &obf_meta_graph);
  int ObfuscateSubGraph(const schema::SubGraph *sub_graph, std::unique_ptr<schema::SubGraphT> &obf_sub_graph);
  bool ObfuscateTensors(const schema::MetaGraph *meta_graph, std::unique_ptr<schema::MetaGraphT> &obf_meta_graph,
                        std::unique_ptr<schema::ObfMetaDataT> &obf_meta_data);
  bool ObfuscateNodes(const schema::MetaGraph *meta_graph, std::unique_ptr<schema::MetaGraphT> &obf_meta_graph,
                      std::unique_ptr<schema::ObfMetaDataT> &obf_meta_data);
  int ObfuscateNodeIndex(schema::CNodeT *obf_cnode, uint32_t tensors_num, bool isJunkNode);
  int ObfuscateIndex(uint32_t &obf_index, uint32_t modulus, uint32_t &masking);
  int ObfuscatePrimitive(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive);
  int SetObfuscateMetaData(std::unique_ptr<schema::MetaGraphT> &obf_meta_graphT,
                           std::unique_ptr<schema::ObfMetaDataT> &obf_meta_data, bool encryptMetaData,
                           const std::string &encrypt_file, const std::string &decrypt_file);
};

int RunObfuscator(int argc, const char **argv);

}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_OBFUSCATOR_OBFUSCATOR_H
