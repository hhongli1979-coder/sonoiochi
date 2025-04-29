/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include <string>
#include <memory>
#include <limits>
#include "reducer.h"
#include "include/backend/distributed/init.h"
#include "debug/profiler/profiler.h"
#include "runtime/pipeline/pipeline.h"
#include "pynative/grad/hook_py.h"
#include "pynative/pynative_utils.h"
#include "pynative/pynative_execute.h"
#include "pynative/grad/function/func_grad.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"

namespace mindspore {
namespace pynative {
namespace distributed {

Reducer::Reducer(
    tensor::BaseTensorPtrList parameters,
    std::string process_group,
    size_t bucket_cap_mb_,
    bool grad_reduce_in_fp32,
    bool average_in_collective, 
    bool static_graph,
    bool find_unused_parameters
):  parameters_(parameters),
    process_group_(std::move(process_group)),
    bucket_cap_mb_(bucket_cap_mb_),
    grad_reduce_in_fp32_(grad_reduce_in_fp32),
    average_in_collective_(average_in_collective),
    bucket_rebuilt(false),
    static_graph_(static_graph),
    find_unused_parameters_(find_unused_parameters),
    has_marked_unused_params_(false),
    expect_comm_reduce(false) {
        world_size_ = mindspore::distributed::collective::CollectiveManager::instance()->GetGroupSize(process_group_);
        gradient_scaling_factor = std::make_shared<tensor::BaseTensor>(1.0f / world_size_);
        PrepareOpStatus();
        initialize_buckets(parameters_);
        initialize_bucket_views();
        register_backward_hooks();
}

void Reducer::PrepareOpStatus() {
  runtime::Pipeline::Get().WaitFrontend();

  const auto &pynative_executor = PyNativeExecutor::GetInstance();
  MS_EXCEPTION_IF_NULL(pynative_executor);
  kernel::pyboost::OpStatus status{false, false, pynative_executor->grad_executor()->custom_bprop_cell_count(),
                                   pynative_executor->forward_executor()->device_target()};
  kernel::pyboost::OpRunStatus::Get().set_run_info(std::move(status));
}

void Reducer::register_backward_hooks() {
    for (size_t variable_idx = 0; variable_idx < parameters_.size(); variable_idx++) {
        auto param = parameters_[variable_idx];

        auto hook = [this, variable_idx](const tensor::BaseTensorPtr& grad) {
            MS_LOG(ERROR) << "grad received in the hook";
            auto [bucket_idx, inner_idx] = variable_locator[variable_idx];
            auto& bucket = buckets_[bucket_idx];
            auto& param = parameters_[variable_idx];


            MS_LOG(ERROR) << "In the autograd hook: received grad " << grad->ToString() << std::endl
                            << " for leaf node " << param->ToString() << std::endl
                            << " with its bucket_view shape" << bucket.bucket_views[inner_idx]->shape()
                            << " is contiguous: " << grad->is_contiguous();
            // if (common::GetEnv("GLOG_v") == "0") {
                // grad->data_sync();
                // MS_LOG(ERROR) << "grad val " << grad->ToStringRepr();
            // }

            //auto res = kernel::pyboost::inplace_copy(bucket.bucket_views[inner_idx], grad);
            auto alpha = std::make_shared<Int64Imm>(1)->cast<ScalarPtr>();

            auto res = kernel::pyboost::inplace_add_ext(bucket.bucket_views[inner_idx], grad, alpha);
            // if no sync is enabled, no need to update pending counter
            if (!expect_comm_reduce) {
                MS_LOG(ERROR) << "Reduce comm is disabled in the hook.";
                return res;
            }

            // mark unused params when sync is enabled
            if (!has_marked_unused_params_) {
                has_marked_unused_params_ = true;
                for (auto& param : unused_params) {
                    auto variable_idx = global_locator[param];
                    auto bucket_idx = variable_locator[variable_idx].first;
                    auto& bucket = buckets_[bucket_idx];
                    bucket.ready_params.insert(param);
                    MS_LOG(ERROR) << "marking unused_param in the hook:" << param->ToString() << " in bucket " << bucket_idx;
                    mark_bucket_ready(bucket_idx);
                }
            }

            auto succuss = bucket.ready_params.insert(param).second;
            if (succuss) {
                mark_bucket_ready(bucket_idx);
                if (should_rebuild_buckets()) {
                    rebuilt_params_.push_back(param);
                }
            }
            return res;
        };
        autograd::RegisterHook::RegisterCppTensorBackwardHook(param, hook);
    }
}

bool Reducer::should_rebuild_buckets() {
    return (static_graph_ || !find_unused_parameters_) && !bucket_rebuilt;
}

void Reducer::mark_bucket_ready(size_t bucket_index) {
    // locate bucket idx
    auto& bucket = buckets_[bucket_index];

    // if bucket ready, trigger comm func
    MS_LOG(ERROR) << "mark bucket idx {" << bucket_index 
                    << "} with ready count {" << bucket.ready_params.size()
                    << "} and bucket size {" << bucket.parameters.size()
                    << "}";
    if (bucket.ready_params.size() == bucket.parameters.size()) {
        MS_LOG(ERROR) << "Bucket is ready; issue bucket." << std::endl;
        all_reduce_bucket(bucket);
        MS_LOG(ERROR) << "Bucket issued!" << std::endl;

        // if last bucket
        if (--buckets_pending == 0) {
            MS_LOG(ERROR) << "all bucket are issued";
            // finalize bucket
            const auto top_cell = PyNativeExecutor::grad_executor()->top_cell();
            top_cell->QueueFinalCallback([this]() {
                runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunExpanderFunc,
                                     "FinalizeBuckets", false);
                MS_LOG(ERROR) << "Finalizing buckets";
                for (auto& bucket:buckets_) {
                    auto& [target, handle] = bucket.comm_handle;
                    handle->Wait();
                    if (average_in_collective_){
                        kernel::pyboost::inplace_div(target, std::make_shared<tensor::BaseTensor>(this->world_size_));
                    }
                }
                if (should_rebuild_buckets()) {
                    this->rebuilt_params_.insert(this->rebuilt_params_.end(), this->unused_params.begin(), this->unused_params.end());
                }
                this->buckets_pending = buckets_.size();
                this->expect_comm_reduce = false;
                MS_LOG(ERROR) << "Finalizing done";
            });
        }
    }
}

void Reducer::all_reduce_bucket(Bucket& bucket) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunExpanderFunc,
                                     "BucketAllReducer", false);
    bucket.ready_params.clear();
    std::string op_type = "sum";
    if (!average_in_collective_) {
        kernel::pyboost::inplace_mul(bucket.gradients, gradient_scaling_factor);
    }
    // inplace allreduce
    bucket.comm_handle = mindspore::kernel::pyboost::dist_comm_allreduce(bucket.gradients,
                                                                         std::make_shared<mindspore::StringImm>(op_type),
                                                                         std::make_shared<mindspore::StringImm>(process_group_));
}

// update bucket views mapping
void Reducer::initialize_bucket_views() {
    for (auto& bucket : buckets_) {
        const auto gradients_ptr = bucket.gradients;
        for (size_t i = 0; i < bucket.parameters.size(); i++) {
            auto& v = bucket.parameters[i];
            const auto offset = bucket.offsets[i];
            auto storage_info = v->storage_info();
            if (storage_info == nullptr) {
                auto ori_shape = v->shape();
                std::vector<ValuePtr> shape_vec;
                for (auto x : ori_shape) {
                    shape_vec.push_back(std::make_shared<Int64Imm>(x));
                }
                auto start_vec = std::vector<ValuePtr>(1, std::make_shared<Int64Imm>(offset));
                auto size_vec = std::vector<ValuePtr>(1, std::make_shared<Int64Imm>(v->DataSize()));

                auto sliced_grad = kernel::pyboost::slice(gradients_ptr,
                                                          std::make_shared<ValueTuple>(start_vec),
                                                          std::make_shared<ValueTuple>(size_vec));
                auto strided_grad = kernel::pyboost::view(sliced_grad, std::make_shared<ValueTuple>(shape_vec));

                bucket.bucket_views.push_back(strided_grad);
                MS_LOG(ERROR) << "initialize param grad view:" << v->ToString()
                    << " with start " << offset << " and size " << v->DataSize();
            } else {
                MS_LOG(ERROR) << "initialize param grad view with storage_info";
                auto ori_shape = storage_info->shape;
                std::vector<ValuePtr> shape_tuple;
                std::transform(ori_shape.begin(), ori_shape.end(), std::back_inserter(shape_tuple), [](int x) { return std::make_shared<Int64Imm>(x);});
                auto shape_tuple_ptr = std::make_shared<ValueTuple>(shape_tuple);

                auto ori_strides = storage_info->strides;
                std::vector<ValuePtr> strides_tuple;
                std::transform(ori_strides.begin(), ori_strides.end(), std::back_inserter(strides_tuple), [](int x) { return std::make_shared<Int64Imm>(x);});
                auto strides_tuple_ptr = std::make_shared<ValueTuple>(strides_tuple);

                tensor::BaseTensorPtr strided_grad = kernel::pyboost::as_strided(gradients_ptr, shape_tuple_ptr, strides_tuple_ptr, std::make_shared<Int64Imm>(offset));
                bucket.bucket_views.push_back(strided_grad);
            }
        }
    }
}

tensor::BaseTensorPtrList Reducer::get_bucket_for_debug() {
    tensor::BaseTensorPtrList ret;
    for (auto& bucket : buckets_) {
        ret.push_back(bucket.gradients);
    }
    return ret;
}

void Reducer::dump_classinfo_debug() {
    std::ostream& os = std::cout;
    os << "********** Reducer Class Info Dump **********\n";

    os << "buckets_ size: " << buckets_.size() << "\n";
    for (size_t i = 0; i < buckets_.size(); ++i) {
        os << "Bucket[" << i << "]:\n";
        os << "    parameters size: " << buckets_[i].parameters.size() << "\n";
        os << "    ready_params size: " << buckets_[i].ready_params.size() << "\n";
        os << "    offsets size: " << buckets_[i].offsets.size() << "\n";
        for (size_t j = 0; j < buckets_[i].offsets.size(); ++j) {
            os << "    offsets[" << j << "]: " << buckets_[i].offsets[j] << "\n";
        }
        os << "    bucket_views size: " << buckets_[i].bucket_views.size() << "\n";
        for (size_t j = 0; j < buckets_[i].bucket_views.size(); ++j) {
            os << "    bucket_views[" << j << "]: " << buckets_[i].bucket_views[j]->shape() << "\n";
        }
        os << "    gradients shape: " << buckets_[i].gradients->shape() << "\n";
        os << "    bucket_size: " << buckets_[i].bucket_size << "\n";
        os << "    ready_for_reduce: " << std::boolalpha << buckets_[i].ready_for_reduce << "\n";
    }
    os << "bucket_indices size: " << bucket_indices.size() << "\n";
    for (size_t i = 0; i < bucket_indices.size(); ++i) {
        os << "bucket_indices[" << i << "]: ";
        for (size_t j = 0; j < bucket_indices[i].size(); ++j) {
            os << bucket_indices[i][j] << " ";
        }
        os << "\n";
    }
    os << "variable_locator size: " << variable_locator.size() << "\n";
    for (size_t i = 0; i < variable_locator.size(); ++i) {
        os << "variable_locator[" << i << "]: (" << variable_locator[i].first << ", " << variable_locator[i].second << ")\n";
    }

    os << "gradient_scaling_factor val " << gradient_scaling_factor->ToStringRepr() << "\n";
    os << "world_size_ " << world_size_ << "\n";
    os << "buckets_pending " << buckets_pending << "\n";
    os << "bucket_cap_mb_ " << bucket_cap_mb_ << "\n";
}

// init buckets
// 1. first bucket is 1M by default
// 2. build buckets
// 3. update metadata
size_t kDefaultBucketCapMb = 25;
size_t kDefaultFirstBucketCapByte = int(1024 * 1024);
void Reducer::initialize_buckets(tensor::BaseTensorPtrList& parameters) {
    size_t current_bucket_size = 0;
    Bucket current_bucket;
    TypeId bucket_dtype = kTypeUnknown;
    ssize_t itemsize = 0;
    int global_idx = 0;
    bool inited = !global_locator.empty();

    // if rebuild enabled, do not bucketing
    size_t current_bucket_size_limit;
    if (false && !inited && should_rebuild_buckets()) {
        current_bucket_size_limit = std::numeric_limits<size_t>::max();
    } else {
        current_bucket_size_limit = bucket_cap_mb_ == kDefaultBucketCapMb ? kDefaultFirstBucketCapByte : bucket_cap_mb_ * 1024 * 1024;
    }

    std::vector<size_t> bucket_indice;

    // traverse from backward to construct a small bucket at first by default
    for (size_t i = 0; i < parameters.size(); ++i) {
        auto& param = parameters[i];

        if (!inited) {
            global_locator[param] = i;
            global_idx = i;
        } else {
            global_idx = global_locator[param];
        }
        itemsize = param->data().itemsize();
        if (bucket_dtype == kTypeUnknown) {
            bucket_dtype = param->data_type();
        } else {
            MS_EXCEPTION_IF_CHECK_FAIL(bucket_dtype == param->data_type(), "All parameters in a bucket must have the same dtype.");
        }
        current_bucket.offsets.push_back(current_bucket_size);
        current_bucket.parameters.push_back(param);
        bucket_indice.push_back(global_idx);
        current_bucket_size += param->DataSize(); // number of elements

        // create new according to bucket_cap_mb_
        if (current_bucket_size * itemsize >= current_bucket_size_limit) {
            current_bucket.bucket_size = current_bucket_size;
            // host to device? 怎么保证的
            current_bucket.gradients = std::make_shared<tensor::Tensor>(tensor::Tensor(bucket_dtype, current_bucket_size));
            buckets_.push_back(std::move(current_bucket));
            bucket_indices.push_back(std::move(bucket_indice)); // note
            MS_LOG(ERROR) << "bucketing " << current_bucket.parameters.size()
                            << " params with total number of elements "<< current_bucket_size
                            << " and bucket size limit " << current_bucket_size_limit
                            << " and total buckets size" << buckets_.size();

            bucket_indice.clear();
            current_bucket = Bucket();
            current_bucket_size = 0;
            current_bucket_size_limit = bucket_cap_mb_ * 1024 * 1024;
        }
    }

    if (!current_bucket.parameters.empty()) {
        MS_LOG(ERROR) << "bucketing left " << current_bucket.parameters.size()
                        << " params with total bucket size "<< current_bucket_size;
        current_bucket.bucket_size = current_bucket_size;
        current_bucket.gradients = std::make_shared<tensor::Tensor>(tensor::Tensor(bucket_dtype, current_bucket_size));
        buckets_.push_back(std::move(current_bucket));
        bucket_indices.push_back(std::move(bucket_indice));
    }
    buckets_pending = buckets_.size();

    // reverse map
    variable_locator.reserve(parameters.size());
    for (size_t bucket_idx = 0; bucket_idx < bucket_indices.size(); bucket_idx++) {
        auto& bucket_indice = bucket_indices[bucket_idx];
        for (size_t inner_idx = 0; inner_idx < bucket_indice.size(); inner_idx++) {
            int variable_idx = bucket_indice[inner_idx];
            variable_locator[variable_idx] = std::make_pair(bucket_idx, inner_idx);
            MS_LOG(ERROR) << "initialized buckets: param " << parameters_[variable_idx]->ToString()
                                                             << " ,variable_idx " << variable_idx
                                                             << " ,bucket_idx "   << bucket_idx
                                                             << " ,inner_idx "    << inner_idx
                                                             << " ,param offset " << buckets_[bucket_idx].offsets[inner_idx];
        }
    }
}

void Reducer::zero_grad() {
    runtime::Pipeline::Get().WaitFrontend();
    for (auto& bucket : buckets_) {
        auto outputs = kernel::pyboost::inplace_zero(bucket.gradients);
    }
}

void Reducer::prepare_for_backward(const tensor::BaseTensorPtrList &outputs) {
    expect_comm_reduce = true;
    if (find_unused_parameters_) {
        MS_LOG(ERROR) << "searching unused parameters!";
        unused_params.clear();
        has_marked_unused_params_ = false;
        (void)find_unused_parameters(outputs);
    }
}

void Reducer::prepare_for_forward() {

}

// Note: The `unused_params` contain pruning params which are in the forward path but not in the backward path
//   and those params' hook will also be triggered.
tensor::BaseTensorPtrList Reducer::find_unused_parameters(const tensor::BaseTensorPtrList &outputs) {
    unused_params = autograd::FuncGrad::SearchUnusedParameters(outputs, parameters_);
    MS_LOG(ERROR) << "unused param count:" << unused_params.size() << std::endl;
    return unused_params;
}

void Reducer::rebuild_buckets() {
    // save old bucket info
    if (!should_rebuild_buckets() || rebuilt_params_.empty()) {
        MS_LOG(ERROR) << "Reducer buckets should not be rebuilt in this iteration with should_rebuild_buckets " << should_rebuild_buckets();
        return;
    }
    auto old_buckets = std::move(buckets_);
    auto old_bucket_indices = std::move(bucket_indices);
    MS_LOG(ERROR) << "Reducer buckets have been rebuilt in this iteration.";

    // reinit buckets
    MS_LOG(ERROR) << "rebuilding: rebuilt_params size " << rebuilt_params_.size() << " parameter size " << parameters_.size();
    for (auto x:rebuilt_params_) {
        MS_LOG(ERROR) << x->ToString() << " ";
    }

    initialize_buckets(rebuilt_params_);
    initialize_bucket_views();

    // copy old buffers to rebuilt buffers
    for (size_t old_bucket_idx = 0; old_bucket_idx < old_buckets.size(); old_bucket_idx++) {
        auto& old_bucket = old_buckets[old_bucket_idx];
        auto& old_indice = old_bucket_indices[old_bucket_idx];
        MS_LOG(ERROR) << "rebuilding: old_bucket_idx" << old_bucket_idx;
        for (size_t old_inner_idx = 0; old_inner_idx < old_bucket.parameters.size(); old_inner_idx++) {
            size_t variable_idx = old_indice[old_inner_idx];
            MS_LOG(ERROR) << "rebuilding: variable idx: " << variable_idx;
            auto [new_bucket_idx, new_inner_idx] = variable_locator[variable_idx];
            MS_LOG(ERROR) << "rebuilding: inplace copy old gradient data" << buckets_[new_bucket_idx].bucket_views[new_inner_idx]->shape()
                           << " " << old_bucket.bucket_views[old_inner_idx]->shape();
            auto res = kernel::pyboost::inplace_copy(buckets_[new_bucket_idx].bucket_views[new_inner_idx], old_bucket.bucket_views[old_inner_idx]);
        }
    }
    bucket_rebuilt = true;
}

} //namespace distributed
} //namespace pynative
} // namespace mindspore