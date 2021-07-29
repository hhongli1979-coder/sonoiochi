/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: os utility functions
 * Author: w00307748
 * Create: 2019-2-14
 */

#ifndef LITEBUS_OS_UTILS_H
#define LITEBUS_OS_UTILS_H
#ifdef USE_FUSE_CAL
#include <assert.h>
#include <errno.h>
#include <fts.h>
#include <sys/stat.h>
#include <unistd.h>
#include <iostream>
#include <map>
#include <vector>
#include <memory>
#include <string>
#include "include/mindrt.hpp"
#include "async/option.h"
#include "async/future.h"
#include "actor/log.h"
#include "utils/string_utils.h"
#include "utils/protoc_utils.h"
namespace mindspore {
namespace os {
constexpr char PATH_SEPARATOR = '/';
constexpr int ERROR_LENTH = 1024;
constexpr int BUFFER_SIZE_KB = 1024;
constexpr int BUFFER_SIZE_COUNT = 8;
constexpr int BUFFER_CONTENT_COUNT = 64;
constexpr int READ_FAIL = -1;
constexpr int POLL_OPEN_MAX = 1024;
constexpr int MAX_POLL_SIZE = 1;
constexpr size_t BUFFER_READ_SIZE = (BUFFER_SIZE_COUNT * BUFFER_SIZE_KB);
constexpr size_t BUFFER_CONTENT_SIZE = (BUFFER_SIZE_KB * BUFFER_CONTENT_COUNT);
constexpr size_t ENV_VAR_MAX_LENGTH = 1280;

enum DIR_AUTH {
  DIR_AUTH_600 = 600,
  DIR_AUTH_700 = 700,
  DIR_AUTH_750 = 0750,
};

inline std::string Join(const std::string &path1, const std::string &path2, const char _separator = PATH_SEPARATOR) {
  const std::string separator = mindspore::strings::ToString(_separator).Get();
  return mindspore::strings::Remove(path1, separator, mindspore::strings::SUFFIX) + separator +
         mindspore::strings::Remove(path2, separator, mindspore::strings::PREFIX);
}

std::string Strerror(int errno_);
mindspore::Option<int> Mkdir(const std::string &directory, const bool recursive = true,
                             const DIR_AUTH dirAuth = DIR_AUTH_750);

inline mindspore::Option<int> Rm(const std::string &path) {
  if (::remove(path.c_str()) != 0) {
    return mindspore::Option<int>(-1);
  }

  return mindspore::Option<int>(mindspore::MindrtNone());
}

mindspore::Option<int> Rmdir(const std::string &directory, bool recursive = true);

inline void SetEnv(const std::string &key, const std::string &value, bool overwrite = true) {
  ::setenv(key.c_str(), value.c_str(), overwrite ? 1 : 0);
}

inline void UnSetEnv(const std::string &key) { ::unsetenv(key.c_str()); }

mindspore::Option<std::string> GetEnv(const std::string &key, size_t maxLength = ENV_VAR_MAX_LENGTH);

bool ExistPath(const std::string &path);

mindspore::Option<std::vector<std::string>> Ls(const std::string &directory);

mindspore::Option<int> Chown(const std::string &user, const std::string &path, bool recursive = true);

std::map<std::string, std::string> Environment();

mindspore::Option<std::string> Read(const std::string &inputPath);

mindspore::Option<std::string> RealPath(const std::string &inputPath, const int reserveLen = 0);

std::string GetFileName(const std::string &path);

int CloseOnExec(int fd);

inline int Nonblock(int fd);

std::string ReadPipe(int fd);

class PipeReadActor : public ActorBase {
 public:
  explicit PipeReadActor(const std::string &name) : ActorBase(name) {}
  ~PipeReadActor() {}
  std::string ReadPipeByPoll(int fd);
  // void ReadFromPipe, read by actor;readAsync:read once return atonce, long readMaxSize
  void ReadFromPipe(int fd, std::shared_ptr<Promise<std::string>> promise, AID aid,
                    std::shared_ptr<std::string> pipeContent, bool readASync = true,
                    int readMaxSize = BUFFER_CONTENT_SIZE);
};

mindspore::Future<std::string> ReadPipeAsync(int fd, bool readASync = true);

}  // namespace os
}  // namespace mindspore
#endif
#endif
