/**
 * Copyright 2019-2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_UTILS_STACKTRACE_H_
#define MINDSPORE_CORE_UTILS_STACKTRACE_H_

#ifdef USING_LINUX

#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <sys/wait.h>

#include <array>
#include <csignal>
#include <memory>
#include <sstream>
#include <string>

#define STACKTRACE_DEPTH 1024
#define ADDR2LINE_MAX_STRLEN 1024

template <std::size_t max_depth>
struct StackTrace {
  std::shared_ptr<std::array<void *, max_depth>> call_stack = nullptr;
  size_t size = 0;
};

template <std::size_t max_depth = STACKTRACE_DEPTH>
static inline StackTrace<max_depth> generate_stacktrace() {
  std::shared_ptr<std::array<void *, max_depth>> call_stack = std::make_shared<std::array<void *, max_depth>>();
  size_t size = backtrace(call_stack->data(), max_depth);
  return StackTrace<max_depth>{call_stack, size};
}

inline std::string demangle(const char *name) {
  if (name == nullptr) {
    return {};
  }
  int status = -4;
  std::unique_ptr<char, void (*)(void *)> res{abi::__cxa_demangle(name, NULL, NULL, &status), std::free};
  return (status == 0) ? res.get() : name;
}

const unsigned char to_hex_array_bytes[] = "0123456789ABCDEF";

template <class T>
inline std::array<char, 2 + sizeof(void *) * 2 + 1> to_hex_array(T addr) noexcept {
  std::array<char, 2 + sizeof(void *) * 2 + 1> ret = {"0x"};
  ret.back() = '\0';
  static_assert(!std::is_pointer<T>::value);

  const std::size_t s = sizeof(T);

  char *out = ret.data() + s * 2 + 1;

  for (std::size_t i = 0; i < s; ++i) {
    const unsigned char tmp_addr = (addr & 0xFFu);
    *out = to_hex_array_bytes[tmp_addr & 0xF];
    --out;
    *out = to_hex_array_bytes[tmp_addr >> 4];
    --out;
    addr >>= 8;
  }

  return ret;
}

inline std::array<char, 2 + sizeof(void *) * 2 + 1> to_hex_array(void *addr) noexcept {
  return to_hex_array(reinterpret_cast<std::make_unsigned<std::ptrdiff_t>::type>(addr));
}

class addr2line_pipe {
  ::FILE *p;
  ::pid_t pid;

 public:
  explicit addr2line_pipe(const char *flag, const char *exec_path, const char *addr) noexcept : p(0), pid(0) {
    int pdes[2];

    char prog_name[] = "/usr/bin/addr2line";

    char *argp[] = {prog_name, const_cast<char *>(flag), const_cast<char *>(exec_path), const_cast<char *>(addr), 0};

    if (::pipe(pdes) < 0) {
      return;
    }

    pid = ::fork();
    switch (pid) {
      case -1:
        // Failed...
        ::close(pdes[0]);
        ::close(pdes[1]);
        return;

      case 0:
        // We are the child.
        ::close(STDERR_FILENO);
        ::close(pdes[0]);
        if (pdes[1] != STDOUT_FILENO) {
          ::dup2(pdes[1], STDOUT_FILENO);
        }

        // Do not use `execlp()`, `execvp()`, and `execvpe()` here!
        // `exec*p*` functions are vulnerable to PATH variable evaluation
        // attacks.
        ::execv(prog_name, argp);
        ::_exit(127);
    }

    p = ::fdopen(pdes[0], "r");
    ::close(pdes[1]);
  }

  operator ::FILE *() const noexcept { return p; }

  ~addr2line_pipe() noexcept {
    if (p) {
      ::fclose(p);
      int pstat = 0;
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &pstat, 0);
    }
  }
};

inline std::string addr2line(const char *filename, const char *addr_offset) {
  if (filename[0] == '\0') {
    return "";
  }

  addr2line_pipe p("-Cpe", filename, addr_offset);

  if (!p) {
    return "";
  }

  char data[ADDR2LINE_MAX_STRLEN];
  while (!::feof(p)) {
    if (::fgets(data, sizeof(data), p)) {
      if (data[0] == '?') {
        return "";
      }
      auto result = std::string(data);
      result.pop_back();
      return result;
    } else {
      break;
    }
  }
  return "";
}
struct python_filter {
  bool operator()(std::string_view filename) {
    return filename == "python" || filename == "python3" || filename.find("libpython") != std::string::npos;
  }
};

template <typename... filters>
struct filename_filter {
  bool operator()(std::string_view filename) { return (filters()(filename) || ...); }
};
template <size_t max_depth>
std::string get_stacktrace_string(const StackTrace<max_depth> &stacktrace) {
  std::ostringstream sout;
  backtrace_symbols(stacktrace.call_stack->data(), stacktrace.size);
  Dl_info info;
  for (size_t i = 1; i < stacktrace.size; ++i) {
    if (dladdr((*stacktrace.call_stack)[i], &info) && info.dli_fname) {
      if (info.dli_sname == nullptr && info.dli_fname == nullptr) {
        continue;
      }
      if (filename_filter<python_filter>()(info.dli_fname)) {
        continue;
      }

      auto demangled = demangle(info.dli_sname);
      auto addr_offset = to_hex_array(reinterpret_cast<unsigned char *>((*stacktrace.call_stack)[i]) -
                                      reinterpret_cast<unsigned char *>(info.dli_fbase));
#ifdef STACKTRACE_ADDR2LINE
      auto source_info = addr2line(info.dli_fname, addr_offset.data());
#else
      std::string source_info{};
#endif
      sout << "#" << i - 1 << " " << (*stacktrace.call_stack)[i] << " in";
      if (!demangled.empty()) {
        sout << " " << demangled;
      }
      if (info.dli_fname != nullptr) {
        sout << " [" << info.dli_fname << " + " << addr_offset.data() << "]";
      }
      if (!source_info.empty()) {
        sout << " at " << source_info;
      }
      sout << std::endl;
    }
  }
  return sout.str();
}

#endif
#endif  // MINDSPORE_CORE_UTILS_STACKTRACE_H_
