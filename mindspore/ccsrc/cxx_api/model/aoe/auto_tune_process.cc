/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "cxx_api/model/aoe/auto_tune_process.h"
#include "aoe/aoe.h"
#include "aoe/aoe_errcodes.h"
#include <cstdio>
#include <iostream>
#include <tuple>
#include <vector>
#include <string>
#include <map>

namespace mindspore {
namespace {
constexpr int kBuffSize = 1024;
const std::map<std::string, std::string> kTuneModeMap = {{"1", "subgraph tuning"}, {"2", "operator tuning"}};
}  // namespace

static std::string SaveAirGraphToFile(const std::shared_ptr<AclModelOptions> &options,
                                      const transform::DfGraphPtr &graph) {
  std::string air_path = options->GetOmFilePath();
  if (air_path.empty()) {
    air_path = "/tmp";
    MS_LOG(INFO) << "Air path of options is empty, set default path: /tmp";
  }
  auto dir_pos = air_path.find_last_of('/');
  if (dir_pos != std::string::npos) {
    air_path = "/tmp" + air_path.substr(dir_pos) + ".air";
  } else {
    air_path = "/tmp/" + air_path + ".air";
  }
  MS_LOG(INFO) << "Air graph file path: " << air_path;
  auto ret = graph->SaveToFile(air_path.c_str());
  if (ret != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Failed to save air graph.";
    return "";
  }
  return air_path;
}

static std::vector<std::string> GetAoeMode(const std::shared_ptr<AclModelOptions> &options) {
  std::string aoe_mode = options->GetAoeMode();
  std::vector<std::string> tune_mode;
  // 1: subgraph tuning; 2: operator tuning
  if (aoe_mode.find("subgraph tuning") != std::string::npos) {
    tune_mode.emplace_back("1");
  }
  if (aoe_mode.find("operator tuning") != std::string::npos) {
    tune_mode.emplace_back("2");
  }
  return tune_mode;
}

static Status ExecuteAoe(const std::shared_ptr<AclModelOptions> &options, const transform::DfGraphPtr &graph,
                         const std::string &air_path) {
  MS_LOG(INFO) << "Start to aoe.";
  std::string aoe_path = "aoe";  //  real path is already set in env PATH
  auto aoe_modes = GetAoeMode(options);
  std::map<std::string, std::string> init_options;
  std::map<std::string, std::string> build_options;
  std::tie(init_options, build_options) = options->GenAclOptions();
  std::string aoe_options = options->GenAoeOptions(&aoe_modes);
  std::string dynamic_option;
  if (build_options.find(ge::ir_option::DYNAMIC_BATCH_SIZE) != build_options.end() &&
      aoe_options.find("dynamic_batch_size") == std::string::npos) {
    dynamic_option = " --dynamic_batch_size=\"" + build_options[ge::ir_option::DYNAMIC_BATCH_SIZE] + "\"";
  } else if (build_options.find(ge::ir_option::DYNAMIC_IMAGE_SIZE) != build_options.end() &&
             aoe_options.find("dynamic_image_size") == std::string::npos) {
    dynamic_option = " --dynamic_image_size=\"" + build_options[ge::ir_option::DYNAMIC_IMAGE_SIZE] + "\"";
  } else if (build_options.find(ge::ir_option::DYNAMIC_DIMS) != build_options.end() &&
             aoe_options.find("dynamic_dims") == std::string::npos) {
    dynamic_option = " --dynamic_dims=\"" + build_options[ge::ir_option::DYNAMIC_DIMS] + "\"";
    if (aoe_options.find("input_format") == std::string::npos) {
      dynamic_option += " --input_format=ND";
    }
  }
  std::string input_shape;
  if (build_options.find(ge::ir_option::INPUT_SHAPE) != build_options.end() &&
      aoe_options.find("input_shape") == std::string::npos) {
    input_shape = " --input_shape=\"" + build_options[ge::ir_option::INPUT_SHAPE] + "\"";
  }
  try {
    for (auto &mode : aoe_modes) {
      std::cout << "Start to " << kTuneModeMap.at(mode) << std::endl;
      std::string cmd = aoe_path + " --framework=1" + " --model=" + air_path + " --job_type=" + mode + dynamic_option +
                        input_shape + aoe_options;
      MS_LOG(DEBUG) << "Aoe cmd is " << cmd;
      auto fp = popen(cmd.c_str(), "r");
      std::string result;
      if (fp != nullptr) {
        char buf[kBuffSize] = {0};
        while (fgets(buf, kBuffSize, fp) != nullptr) {
          result += buf;
        }
        (void)pclose(fp);
      }
      if (result.find("Aoe process finished") == std::string::npos) {
        MS_LOG(ERROR) << "Aoe process failed, mode= " << kTuneModeMap.at(mode);
        return kMCFailed;
      }
      MS_LOG(INFO) << result;
      std::cout << result << std::endl;
    }
    return kSuccess;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Execute aoe failed: " << e.what();
  } catch (...) {
    MS_LOG(ERROR) << "Execute aoe failed.";
  }
  return kMCFailed;
}

Status AutoTuneProcess::AoeOfflineTurningGraph(const std::weak_ptr<AclModelOptions> &options,
                                               const transform::DfGraphPtr &graph) {
  auto option_ptr = options.lock();
  if (option_ptr == nullptr) {
    MS_LOG(ERROR) << "Option ptr is nullptr.";
    return kMCFailed;
  }
  std::map<std::string, std::string> global_maps = option_ptr->GetAoeGlobalOptionsMap();
  if (option_ptr->GetAoeMode().empty() && (global_maps.find("job_type") == global_maps.end())) {
    MS_LOG(DEBUG) << "Aoe mode is empty, no need to enable aoe.";
    return kSuccess;
  }
  auto air_path = SaveAirGraphToFile(option_ptr, graph);
  if (air_path.empty()) {
    MS_LOG(ERROR) << "Save air graph to file failed.";
    return kMCFailed;
  }
  if (ExecuteAoe(option_ptr, graph, air_path) != kSuccess) {
    MS_LOG(ERROR) << "Execute aoe failed, air path=" << air_path;
    return kMCFailed;
  }
  if (remove(air_path.c_str()) != 0) {
    MS_LOG(ERROR) << "Remove air file failed, file path= " << air_path;
    return kMCFailed;
  }
  return kSuccess;
}

Status InvokeAoeTuningGraph(ge::Session *ge_session, const transform::DfGraphPtr &graph,
                            const std::map<ge::AscendString, ge::AscendString> &tuningOptions) {
  uint64_t sessionId = 0;
  Aoe::AoeStatus status = Aoe::AoeCreateSession(sessionId);
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeCreateSession failed.";
    return kMCFailed;
  }
  std::cout << "->AoeCreateSession success." << std::endl;

  status = Aoe::AoeSetGeSession(sessionId, ge_session);
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeSetGeSession failed.";
    return kMCFailed;
  }
  std::cout << "->AoeSetGeSession success." << std::endl;

  status = Aoe::AoeSetTuningGraph(sessionId, *graph);
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeSetTuningGraph failed.";
    return kMCFailed;
  }
  std::cout << "->AoeSetTuningGraph success." << std::endl;

  status = Aoe::AoeTuningGraph(sessionId, tuningOptions);
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeTuningGraph failed.";
    (void)Aoe::AoeDestroySession(sessionId);
    return kMCFailed;
  }
  std::cout << "->AoeTuningGraph success." << std::endl;

  status = Aoe::AoeDestroySession(sessionId);
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeDestroySession failed.";
    return kMCFailed;
  }
  return kSuccess;
}

Status InvokeAoeFinalization() {
  const Aoe::AoeStatus status = Aoe::AoeFinalize();
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeFinalize failed.";
    return kMCFailed;
  }
  return kSuccess;
}

Status InvokeAoeInitialize(const std::map<ge::AscendString, ge::AscendString> &globalOptions) {
  const Aoe::AoeStatus status = Aoe::AoeInitialize(globalOptions);
  if (status != Aoe::AOE_SUCCESS) {
    MS_LOG(ERROR) << "AoeInitialize failed.";
    return kMCFailed;
  }
  return kSuccess;
}

namespace AoeOptions {
const GeAscendString JOB_TYPE = GeAscendString("job_type");
const GeAscendString FRAMEWORK = GeAscendString("framework");
const GeAscendString LOG_LEVEL = GeAscendString("log");
const GeAscendString PRECISION_MODE = GeAscendString("precision_mode");

}  // namespace AoeOptions

Status AutoTuneProcess::AoeOnlineTuningGraph(ge::Session *ge_session, const transform::DfGraphPtr &graph,
                                             const std::map<std::string, std::string> &ge_options) {
  MS_LOG(DEBUG) << "->AoeOnlineTurningGraph start.";

  // TODO: Support passing globalOptions and tuneOptions into AoeOnlineTuningGraph.
  std::map<ge::AscendString, ge::AscendString> globalOptions = {
    {AoeOptions::JOB_TYPE, GeAscendString("2")},
  };
  // TODO: Support passing globalOptions and tuneOptions into AoeOnlineTuningGraph.
  std::map<ge::AscendString, ge::AscendString> tuneOptions = {
    {AoeOptions::FRAMEWORK, GeAscendString("1")},
    {AoeOptions::PRECISION_MODE, GeAscendString("force_fp16")},
    {AoeOptions::LOG_LEVEL, GeAscendString("error")},
  };

  if (InvokeAoeInitialize(globalOptions) != kSuccess) {
    MS_LOG(ERROR) << "Failed to call Aoe online tuning.";
    return kMCFailed;
  }
  MS_LOG(DEBUG) << "InvokeAoeInitialize success.";

  if (InvokeAoeTuningGraph(ge_session, graph, tuneOptions) != kSuccess) {
    MS_LOG(ERROR) << "Failed to call Aoe online tuning.";
    if (InvokeAoeFinalization() != kSuccess) {
      MS_LOG(ERROR) << "Failed to call Aoe finalization.";
    }
    return kMCFailed;
  }
  MS_LOG(DEBUG) << "InvokeAoeTuningGraph success.";

  if (InvokeAoeFinalization() != kSuccess) {
    MS_LOG(ERROR) << "Failed to call Aoe finalization.";
    return kMCFailed;
  }
  MS_LOG(DEBUG) << "InvokeAoeFinalization success.";
  return kSuccess;
}
}  // namespace mindspore
