#include "option_parser.h"

#include <vector>
#include <string>
#include <cstring>
#include <iostream>
#include <iomanip>

#include "mindspore/ccsrc/utils/log_adapter.h"

namespace mindspore {
namespace serving {
bool StartWith(const std::string &str, const std::string &expected) {
  return expected.empty() ||
         (str.size() >= expected.size() && memcmp(str.data(), expected.data(), expected.size()) == 0);
}

bool RemovePrefix(std::string *str, const std::string &prefix) {
  if (!StartWith(*str, prefix)) return false;
  str->replace(str->begin(), str->begin() + prefix.size(), "");
  return true;
}

bool Option::ParseInt32(std::string &arg) {
  if (RemovePrefix(&arg, "--") && RemovePrefix(&arg, name_) && RemovePrefix(&arg, "=")) {
    char extra;
    int32_t parsed_value;
    if (sscanf(arg.data(), "%d%c", &parsed_value, &extra) != 1) {
      std::cout << "Parse " << name_ << "Error for option " << arg << std::endl;
      return false;
    } else {
      *int32_default_ = parsed_value;
    }
    return true;
  }

  return false;
}

bool Option::ParseBool(std::string &arg) {
  if (RemovePrefix(&arg, "--") && RemovePrefix(&arg, name_) && RemovePrefix(&arg, "=")) {
    if (arg == "true") {
      *bool_default_ = true;
    } else if (arg == "false") {
      *bool_default_ = false;
    } else {
      std::cout << "Parse " << name_ << " Error for option " << arg << std::endl;
      return false;
    }
    return true;
  }

  return false;
}

bool Option::ParseString(std::string &arg) {
  if (RemovePrefix(&arg, "--") && RemovePrefix(&arg, name_) && RemovePrefix(&arg, "=")) {
    *string_default_ = arg;
    return true;
  }
  return false;
}

bool Option::ParseFloat(std::string &arg) {
  if (RemovePrefix(&arg, "--") && RemovePrefix(&arg, name_) && RemovePrefix(&arg, "=")) {
    char extra;
    float parsed_value;
    if (sscanf(arg.data(), "%f%c", &parsed_value, &extra) != 1) {
      std::cout << "Parse " << name_ << "Error for option " << arg << std::endl;
      return false;
    } else {
      *float_default_ = parsed_value;
    }
    return true;
  }

  return false;
}

Option::Option(const std::string &name, int32_t *default_point, const std::string &usage)
    : name_(name), type_(MS_TYPE_INT32), int32_default_(default_point), usage_(usage) {}

Option::Option(const std::string &name, bool *default_point, const std::string &usage)
    : name_(name), type_(MS_TYPE_BOOL), bool_default_(default_point), usage_(usage) {}

Option::Option(const std::string &name, std::string *default_point, const std::string &usage)
    : name_(name), type_(MS_TYPE_STRING), string_default_(default_point), usage_(usage) {}

Option::Option(const std::string &name, float *default_point, const std::string &usage)
    : name_(name), type_(MS_TYPE_FLOAT), float_default_(default_point), usage_(usage) {}

bool Option::Parse(std::string &arg) {
  bool result = false;
  switch (type_) {
    case MS_TYPE_BOOL:
      result = ParseBool(arg);
      break;
    case MS_TYPE_FLOAT:
      result = ParseFloat(arg);
      break;
    case MS_TYPE_INT32:
      result = ParseInt32(arg);
      break;
    case MS_TYPE_STRING:
      result = ParseString(arg);
      break;
    default:
      break;
  }
  return result;
}

std::shared_ptr<Options> Options::inst_ = nullptr;

Options &Options::Instance() {
  static Options instance;
  return instance;
}

Options::Options() {
  args_ = nullptr;
  CreateOptions();
}

void Options::CreateOptions() {
  args_ = std::make_shared<Arguments>();
  std::vector<Option> options = {
    Option("port", &args_->grpc_port, "Port to listen on for gRPC API, default is 5500"),
    Option("model_name", &args_->model_name, "model name "),
    Option("model_path", &args_->model_path, "the path of the model files"),
    Option("device_id", &args_->device_id, "the device id, default is 0"),
  };
  options_ = options;
}

bool Options::CheckOptions() {
  if (args_->model_name == "" || args_->model_path == "") {
    std::cout << "model_path and model_name should not be null" << std::endl;
    return false;
  }
  if (args_->device_type != "Ascend") {
    std::cout << "device_type only support Ascend right now" << std::endl;
    return false;
  }
  return true;
}

bool Options::ParseCommandLine(int argc, char **argv) {
  if (argc < 2 || (strcmp(argv[1], "--help") == 0)) {
    Usage();
    return false;
  }
  std::vector<std::string> unkown_options;
  for (int i = 1; i < argc; ++i) {
    bool found = false;
    for (auto &option : options_) {
      std::string arg = argv[i];
      if (option.Parse(arg)) {
        found = true;
        break;
      }
    }

    if (found == false) {
      unkown_options.push_back(argv[i]);
    }
  }

  if (!unkown_options.empty()) {
    std::cout << "unkown options:" << std::endl;
    for (const auto &option : unkown_options) {
      std::cout << option << std::endl;
    }
  }
  bool valid = (unkown_options.empty() && CheckOptions());
  if (!valid) {
    Usage();
  }
  return valid;
}

void Options::Usage() {
  std::cout << "USAGE: mindspore-serving [options]" << std::endl;

  for (const auto &option : options_) {
    std::string type;
    switch (option.type_) {
      case Option::MS_TYPE_BOOL:
        type = "bool";
        break;
      case Option::MS_TYPE_FLOAT:
        type = "float";
        break;
      case Option::MS_TYPE_INT32:
        type = "int32";
        break;
      case Option::MS_TYPE_STRING:
        type = "string";
        break;
      default:
        break;
    }
    std::cout << "--" << std::setw(30) << std::left << option.name_ << std::setw(10) << std::left << type
              << option.usage_ << std::endl;
  }
}

}  // namespace serving
}  // namespace mindspore