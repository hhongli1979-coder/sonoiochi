/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: definition of create a sub process
 * Author: w00307748
 * Create: 2019-2-14
 */

#ifndef __LITEBUS_EXEC_HPP__
#define __LITEBUS_EXEC_HPP__

#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <functional>
#include <string>
#include <vector>
#include "async/future.h"
#include "async/try.h"
namespace mindspore {
const int IO_CREATE_ERROR = -1;

/**
 * the IO for input/output/Error that used by child process
 * will have the 3 types
 * Pipe: redirect to pipe
 * File: redirect to a file
 * Filediscriptor
 **/
class ExecIO {
 public:
  struct InFileDescriptor {
    int read = -1;
    Option<int> write = Option<int>(mindspore::MindrtNone());
  };

  struct OutFileDescriptor {
    Option<int> read = Option<int>(mindspore::MindrtNone());
    int write = -1;
  };

  std::function<Try<InFileDescriptor>()> inputSetup;

  std::function<Try<OutFileDescriptor>()> outputSetup;

  ExecIO(const std::function<Try<InFileDescriptor>()> &tInputSetup,
         const std::function<Try<OutFileDescriptor>()> &tOutputSetup)
      : inputSetup(tInputSetup), outputSetup(tOutputSetup){};

  ~ExecIO(){};
  // create a pipe io
  static ExecIO CreatePipeIO();

  // create a File Io
  static ExecIO CreateFileIO(const std::string &filePath);

  // create a File discriptor
  static ExecIO CreateFDIO(int fd);

  // read from pipe
  static std::string ReadPipe(int pipeRead);
};

/**
 * default child Hooks (functions);
 */
class ChildInitHook {
 public:
  static std::function<void()> EXITWITHPARENT() {
    return []() {
      int r = prctl(PR_SET_PDEATHSIG, SIGKILL);
      if (r == -1) ::exit(errno);
    };
  }
};

/**
 * default Parent Init Hooks (functions)
 */
class ParentInitHook {};

// exec command class
class Exec {
 public:
  pid_t GetPid() const { return pid; }

  Future<Option<int>> GetStatus() const { return future; };

  Option<int> GetIn() const { return inStream; }

  Option<int> GetOut() const { return outStream; }

  Option<int> GetErr() const { return errorStream; }

  Exec() : pid(0) {}

  // use bit to describe whether enable or disable
  ~Exec() {
    try {
      //   ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "IO Closed, pid:%d", pid);
      if (inStream.IsSome()) {
        ::close(inStream.Get());
      }
      if (outStream.IsSome()) {
        ::close(outStream.Get());
      }
      if (errorStream.IsSome()) {
        ::close(errorStream.Get());
      }
    } catch (...) {
    }
  }
  /*
  to execute a command
  path          : the command or path of binary executable file
  argv                  :argument for command
  environment        : the environment of the command to execute
  in                      : the in stream of the command
  out                    : the out stream of the command
  error                    : the Error stream of the command
  init_child_funcs   : the functions of the child process to be execute
  init_parent_funcs: the functions of the parent process to be execute after
  create child process invoker should handler exception in hook
  stopReap hook    : functions to be invoke when the process terminate
   */
  static std::shared_ptr<Exec> CreateExec(const std::string &path, const std::vector<std::string> &argv,
                                          const Option<std::map<std::string, std::string>> &environment =
                                            Option<std::map<std::string, std::string>>(MindrtNone()),
                                          const ExecIO &stdIn = ExecIO::CreateFileIO("/dev/null"),
                                          const ExecIO &stdOut = ExecIO::CreateFileIO("/dev/null"),
                                          const ExecIO &stdError = ExecIO::CreateFileIO("/dev/null"),
                                          const std::vector<std::function<void()>> &childInitHooks = {},
                                          const std::vector<std::function<void(pid_t)>> &parentInitHooks = {});

  /*
  command: the command fo shell
  */
  static std::shared_ptr<Exec> CreateExec(const std::string &command,
                                          const Option<std::map<std::string, std::string>> &environment =
                                            Option<std::map<std::string, std::string>>(MindrtNone()),
                                          const ExecIO &stdIn = ExecIO::CreateFileIO("/dev/null"),
                                          const ExecIO &stdOut = ExecIO::CreateFileIO("/dev/null"),
                                          const ExecIO &stdError = ExecIO::CreateFileIO("/dev/null"),
                                          const std::vector<std::function<void()>> &childInitHooks = {},
                                          const std::vector<std::function<void(pid_t)>> &parentInitHooks = {});

 private:
  // process Id of a process
  pid_t pid;

  // the future that will the process will return
  Future<Option<int>> future;

  // the input stream of the child process if any
  Option<int> inStream;

  // the output stream of the child process if any
  Option<int> outStream;

  // the error stream of the child process if any
  Option<int> errorStream;
};

using InFileDescriptor = ExecIO::InFileDescriptor;
using OutFileDescriptor = ExecIO::OutFileDescriptor;
using ChildInitHook = ChildInitHook;
using ParentInitHook = ParentInitHook;

namespace execinternal {
void HandleIOAndHook(const InFileDescriptor &stdIn, const OutFileDescriptor &stdOut, const OutFileDescriptor &stdError,
                     const std::vector<std::function<void()>> &childInitHooks);
}
}  // namespace mindspore

#endif
