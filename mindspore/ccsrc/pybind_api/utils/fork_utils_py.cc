/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include <cerrno>
#include <cstring>
#include <csignal>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include "mindrt/include/fork_utils.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
void PrepareBeforeFork() {
  MS_LOG(DEBUG) << "Parent process before fork.";

  ForkUtils::GetInstance().BeforeFork();

  // If the forked thread does not hold the gil lock, we need to manually acquire the gil lock before forking,
  // otherwise the child process will block when acquiring the gil lock.
  ForkUtils::GetInstance().SetGilHoldBeforeFork(PyGILState_Check());
  if (!ForkUtils::GetInstance().IsGilHoldBeforeFork()) {
    ForkUtils::GetInstance().SetGilState(static_cast<int>(PyGILState_Ensure()));
  }
}

void ParentAtFork() {
  MS_LOG(DEBUG) << "Parent process at fork.";

  // Release the gil lock that was acquired manually before forking.
  if (!ForkUtils::GetInstance().IsGilHoldBeforeFork()) {
    PyGILState_Release(static_cast<PyGILState_STATE>(ForkUtils::GetInstance().GetGilState()));
  }

  ForkUtils::GetInstance().ParentAtFork();
}

void ChildAtFork() {
  MS_LOG(DEBUG) << "Child process at fork.";

  // Release the gil lock that was acquired manually before forking.
  if (!ForkUtils::GetInstance().IsGilHoldBeforeFork()) {
    PyGILState_Release(static_cast<PyGILState_STATE>(ForkUtils::GetInstance().GetGilState()));
  }

#ifdef __linux__
  // prctl(2) is a Linux specific system call.
  // On other systems the following function call has no effect.
  // This is set to ensure that non-daemonic child processes can
  // terminate if their parent terminates before they do.
  MS_LOG(DEBUG) << "Set prctl PR_SET_PDEATHSIG.";
  auto res = prctl(PR_SET_PDEATHSIG, SIGINT);
  if (res < 0) {
    MS_LOG(DEBUG) << "Set prctl PR_SET_PDEATHSIG failed:(" << errno << ")" << strerror(errno);
  }
#endif

  // Reset ms context after fork, and setting device_target to CPU
  MsContext::GetInstance()->ResetContext();

  ForkUtils::GetInstance().ChildAtFork();
}

void RegForkUtils(py::module *m) {
  auto m_sub = m->def_submodule("fork_utils", "submodule for fork");
  (void)m_sub.def("prepare_before_fork", &PrepareBeforeFork, "Callback function called in parent process before fork");
  (void)m_sub.def("parent_at_fork", &ParentAtFork, "Callback function called in parent process after fork");
  (void)m_sub.def("child_at_fork", &ChildAtFork, "Callback function called in child process after fork");
}
}  // namespace mindspore
