#ifndef PERF_H
#define PERF_H
#include <fstream>
#include <iostream>
#include <map>
#include <chrono>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>

namespace mindspore::device {
inline uint64_t GetTick() {
  auto &&ts = std::chrono::system_clock::now();
  const int64_t system_t = std::chrono::duration_cast<std::chrono::nanoseconds>(ts.time_since_epoch()).count();
  return static_cast<uint64_t>(system_t);
}

struct Perf {
  Perf() { std::cout << "Perf constructed." << std::endl; }
  ~Perf() { std::cout << "Perf deconstructed." << std::endl; }

  void Dump(const std::string &key) {
    std::ofstream outfile;
    std::string dir_name = "memory_pool_cost";

    (void)rmdir(dir_name.c_str());
    if (mkdir(dir_name.c_str(), 0755) != 0) {
      if (errno != EEXIST) {
        std::cerr << "Create folder \"" << dir_name << "\" failed." << std::endl;
      }
    }
    const std::string dump_file_name = dir_name + "/" + key + "_" + std::to_string(GetTick()) + "_dump.log";
    outfile.open(dump_file_name, std::ios::out | std::ios::trunc);
    for (const auto &tick : ticks_) {
      outfile << tick << "\n";
    }
    std::sort(ticks_.begin(), ticks_.end());
    // remove outliers
    if (const size_t remove_count = ticks_.size() * kRemovePercent + 1; ticks_.size() > 2 * remove_count) {
      ticks_.erase(ticks_.begin(), ticks_.begin() + remove_count);
      ticks_.erase(ticks_.end() - remove_count, ticks_.end());
    }
    // Calculate mean and median, then print them.
    auto total_size = ticks_.size();
    double median = 0;
    if (total_size & 1) {
      median = ticks_[total_size >> 1];
    } else {
      median = (ticks_[(total_size - 1) >> 1] + ticks_[total_size >> 1]) >> 1;
    }
    outfile << "key : " << key << "\n";
    outfile << "total : " << total_size << "\n";
    outfile << "median : " << median << "ns.\n";
    double sum = 0;
    for (size_t i = 0; i < total_size; i++) {
      sum += ticks_[i];
    }
    const double mean = sum / total_size;
    outfile << "mean : " << mean << "ns.\n";
    outfile.close();

    std::cout << "mean : " << mean << "ns.\n";
    std::cout << "median : " << median << "ns.\n";
  }

  void Record(size_t cost) { ticks_.emplace_back(cost); }

  std::vector<size_t> ticks_;

 private:
  static constexpr double kRemovePercent = 0.01;
};
using PerfPtr = std::shared_ptr<Perf>;

struct PerfCounter {
  ~PerfCounter() {
    std::mutex mutex_;
    for (const auto &kv : perfs_) {
      std::cout << "Dump : " << kv.first << std::endl << std::flush;
      kv.second->Dump(kv.first);
    }
  }

  void Record(const std::string &key, size_t cost) {
    mutex_.lock();
    const auto it = perfs_.find(key);
    if (it == perfs_.end()) {
      perfs_[key] = std::make_shared<Perf>();
    }

    perfs_[key]->Record(cost);
    mutex_.unlock();
  }

  std::mutex mutex_;
  std::map<std::string, PerfPtr> perfs_;
};

inline PerfCounter perf_counter;

struct PerfRecorder {
  explicit PerfRecorder(const std::string &key) : key_(key) {
    start_time_ = GetTick();
    // std::cout << "PerfRecorder constructed." << std::endl;
  }

  ~PerfRecorder() {
    const auto end_time = GetTick();
    const auto cost = end_time - start_time_;
    perf_counter.Record(key_, cost);
  }

  int64_t start_time_;
  std::string key_;
};
}  // namespace mindspore::device
#endif  // PERF_H
