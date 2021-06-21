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

#include "tools/benchmark/benchmark.h"
#include "include/version.h"

#ifndef _WIN32
#include <execinfo.h>

static void DumpBackTraceHandlerSIGSEGV(int iSignum) {
  printf("***************** start get backtrace info ****************\n");
  auto maxDeep = 32;
  auto maxStringLen = 100;
  void *apBuffer[maxStringLen];
  char **ppStrings;
  auto iStackDepth = backtrace(apBuffer, maxDeep);
  if (0 > iStackDepth) {
    printf("Get backtrace depth failed!\n");
    exit(1);
  }
  printf("current stack depth is %d\n", static_cast<int>(iStackDepth));
  ppStrings = backtrace_symbols(apBuffer, iStackDepth);
  if (nullptr == ppStrings) {
    printf("get backtrace failed\n");
    exit(1);
  }
  for (int i = 0; i < iStackDepth; i++) {
    printf("%s\n", ppStrings[i]);
  }
  printf("***************** end get backtrace info ****************\n");
  exit(1);
}
#endif

int main(int argc, const char **argv) {
#ifndef _WIN32
  signal(SIGSEGV, DumpBackTraceHandlerSIGSEGV);
#endif

  MS_LOG(INFO) << mindspore::lite::Version();
  return mindspore::lite::RunBenchmark(argc, argv);
}
