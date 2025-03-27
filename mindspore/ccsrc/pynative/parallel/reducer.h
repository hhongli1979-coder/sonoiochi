#ifndef MIINDSPORE_CCSRC_DISTRIBUTED_REDUCER_H_
#define MIINDSPORE_CCSRC_DISTRIBUTED_REDUCER_H_

#include <map>
#include <memory>
#include <vector>
#include <string>
#include <thread>
#include <utility>
#include "pynative/base.h"
#include "pynative/grad/variable.h"
#include "include/backend/visible.h"
#include "include/common/utils/tensor_py.h"
#include "pynative/op_function/comm_functions.h"

namespace mindspore {
namespace pynative {
namespace distributed {
class BACKEND_EXPORT Reducer {
public:
    // 构造函数
    Reducer(
        tensor::BaseTensorPtrList parameters,
        std::string process_group,
        size_t bucket_cap_mb_,
        bool grad_reduce_in_fp32,
        bool average_in_collective,
        bool enable_mem_align,
        bool static_graph_
    );

    // 主要功能接口
    void prepare_for_backward(const tensor::BaseTensorPtrList &outputs);  // 反向前准备
    void prepare_for_forward();   // 前向前准备  

    // Hook相关
    void register_backward_hooks();
    //void remove_backward_hooks(); 


    // 辅助功能
    //void mark_variable_ready_dense(tensor::Tensor* variable);
    bool should_rebuild_buckets();
    void rebuild_buckets();
    tensor::BaseTensorPtrList find_unused_parameters(const tensor::BaseTensorPtrList &outputs);
    void zero_grad();
    tensor::BaseTensorPtrList get_bucket_for_debug();

private:
    // 内部数据结构
    using BaseTensorPtrSet = std::unordered_set<tensor::BaseTensorPtr>;
    struct Bucket {
        size_t index;
        tensor::BaseTensorPtrList parameters;
        BaseTensorPtrSet ready_params;
        std::vector<size_t> offsets;
        tensor::BaseTensorPtrList bucket_views;
        tensor::BaseTensorPtr gradients;
        size_t bucket_size;
        bool ready_for_reduce;
        size_t pending;
        mindspore::kernel::pyboost::CommRetTuple comm_handle;
    };

    // 通信相关
    void initialize_bucket_views();
    void mark_bucket_ready(size_t bucket_index);
    void all_reduce_bucket(Bucket& bucket);

    // 成员变量
    tensor::BaseTensorPtrList parameters_;
    tensor::BaseTensorPtrList unused_params;
    std::vector<Bucket> buckets_;
    std::vector<std::vector<size_t>> bucket_indices; // list that describes the buckets and the containing param idxs
    using BucketIndexer = std::pair<size_t, size_t>;
    std::vector<BucketIndexer> variable_locator; // param global idx -> (bucket_idx, inner_idx)
    std::unordered_map<tensor::BaseTensorPtr, size_t> global_locator; // map param ptr to its global idx
    //std::vector<std::unique_ptr<BackwardHook>> hooks_;

    tensor::BaseTensorPtrList rebuilt_params_;
    tensor::BaseTensorPtr gradient_scaling_factor;
    std::string process_group_;
    std::int64_t world_size_;
    size_t buckets_pending;
    size_t bucket_cap_mb_;
    bool grad_reduce_in_fp32_;
    bool average_in_collective_;
    bool bucket_rebuilt;
    bool static_graph_;
    bool find_unused_parameters_;
    bool has_marked_unused_params_;
    bool expect_comm_reduce;

    // 内部工具函数
    void initialize_buckets(tensor::BaseTensorPtrList&);
    void PrepareOpStatus();
};

}  // namespace distributed
}  // namespace pynative
}  // namespace mindspore

#endif  // MIINDSPORE_CCSRC_DISTRIBUTED_REDUCER_H_