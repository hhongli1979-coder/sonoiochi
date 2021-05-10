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
#ifndef MINDSPORE_CXX_TESTCASE_UTILS
#define MINDSPORE_CXX_TESTCASE_UTILS

#include <vector>
#include <string>
#include <memory>
#include <sys/stat.h>
#include <dirent.h>
#include "include/api/types.h"

std::vector<std::vector<std::string>> GetAllInputData(std::string_view dir_name);
std::vector<std::string> GetAllBins(std::string_view dir_name);
std::vector<std::string> GetAllFiles(std::string_view dir_name);
DIR *OpenDir(std::string_view dir_name);
std::string RealPath(std::string_view path);
mindspore::Buffer ReadFile(const std::string &file);
mindspore::MSTensor ReadFileToTensor(const std::string &file);
void SaveFile(int idx, mindspore::MSTensor buffer, const std::string &file_path);
#endif
