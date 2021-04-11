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

#ifndef MSLITE_FL_BERT_TRAIN_H
#define MSLITE_FL_BERT_TRAIN_H

#include "include/train/train_session.h"
#include <string>
using mindspore::session::TrainSession;
int SetBertInputs(const std::string &train_file, const std::string &vocab_file);
int SetBertInputsFromArray(const std::string &train_file, std::string vocab_file[],int vocab_size);
void FreeBertInput();
std::vector<int> GetBertInferRes(TrainSession *session);
int InferFromVocabArr(TrainSession *session, const std::string &input_str, std::string vocab_array[],int vocab_size);
int TrainBert(TrainSession *session, const std::string &ms_file, int batch_size, int epoches);
int TrainBertFromBuffer(TrainSession *session, int batch_size, int epoches,
                        char *model_buffer, size_t *model_len);
float InferBert(TrainSession *session);
int InferFromVocabFile(TrainSession *session, const std::string &input_str, const std::string &vocab_file);
#endif  // MSLITE_FL_BERT_TRAIN_H
