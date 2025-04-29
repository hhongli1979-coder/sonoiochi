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

    // main API func
    void prepare_for_backward(const tensor::BaseTensorPtrList &outputs);
    void prepare_for_forward();

    bool should_rebuild_buckets();
    void rebuild_buckets();
    tensor::BaseTensorPtrList find_unused_parameters(const tensor::BaseTensorPtrList &outputs);
    void zero_grad();
    tensor::BaseTensorPtrList get_bucket_for_debug();
    void dump_classinfo_debug();

private:
    // inner member
    using BaseTensorPtrSet = std::unordered_set<tensor::BaseTensorPtr>;
    struct Bucket {
        tensor::BaseTensorPtrList parameters;
        BaseTensorPtrSet ready_params;
        std::vector<size_t> offsets;
        tensor::BaseTensorPtrList bucket_views;
        tensor::BaseTensorPtr gradients;
        size_t bucket_size;
        bool ready_for_reduce;
        mindspore::kernel::pyboost::CommRetTuple comm_handle;
    };

    tensor::BaseTensorPtrList parameters_;
    tensor::BaseTensorPtrList unused_params;
    std::vector<Bucket> buckets_;
    std::vector<std::vector<size_t>> bucket_indices; // list that describes the buckets and the containing param idxs
    using BucketIndexer = std::pair<size_t, size_t>;
    std::vector<BucketIndexer> variable_locator; // map param global idx -> (bucket_idx, inner_idx)
    std::unordered_map<tensor::BaseTensorPtr, size_t> global_locator; // map param ptr to its global idx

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

    // comm related func
    void initialize_bucket_views();
    void mark_bucket_ready(size_t bucket_index);
    void all_reduce_bucket(Bucket& bucket);

    // inner helper func
    void register_backward_hooks();
    void initialize_buckets(tensor::BaseTensorPtrList&);
    void PrepareOpStatus();
};

}  // namespace distributed
}  // namespace pynative
}  // namespace mindspore

#endif  // MIINDSPORE_CCSRC_DISTRIBUTED_REDUCER_H_