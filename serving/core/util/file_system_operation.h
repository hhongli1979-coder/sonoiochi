#ifndef MINDSPORE_SERVING_FILE_SYSTEM_OPERATION_H_
#define MINDSPORE_SERVING_FILE_SYSTEM_OPERATION_H_

#include <string>
#include <vector>
#include <ctime>

namespace mindspore {
namespace serving {
char *ReadFile(const char *file, size_t *size);
bool DirOrFileExist(std::string &file_path);
std::vector<std::string> GetAllSubDirs(std::string &dir_path);
time_t GetModifyTime(std::string &file_path);
}  // namespace serving
}  // namespace mindspore

#endif  // !MINDSPORE_SERVING_FILE_SYSTEM_OPERATION_H_