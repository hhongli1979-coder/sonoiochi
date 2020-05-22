//
// Created by hgq on 2020/5/21.
//

#include "run.h"
#include "include/inference.h"

void MSMINNIE_API Run() {
  auto *graphBuf = new char[10];
  size_t size = 10;
  auto session = mindspore::inference::CreateSession(graphBuf, size, mindspore::kCPUDevice, 0);
  if (session == nullptr) {
    MS_LOG(ERROR) << "Create session return nullptr";
  } else {
    MS_LOG(INFO) << "Create session success";
  }
}
