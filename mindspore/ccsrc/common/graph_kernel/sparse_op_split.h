#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_SPARSE_OP_SPLIT_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_SPARSE_OP_SPLIT_H_

#include "backend/common/optimizer/pass.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "ir/primitive.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/optimizer/helper.h"
#include "common/graph_kernel/graph_kernel_helper.h"
#include "../core/abstract/utils.h"
#include "common/graph_kernel/core/graph_builder.h"
#include "../core/ir/tensor.h"
#include "common/graph_kernel/core/graph_kernel_utils.h"
#include "include/common/utils/python_adapter.h"
#include "common/graph_kernel/graph_kernel_flags.h"
#include "minddata/dataset/core/data_type.h"
#include "../core/ir/func_graph_cloner.h"

#include <unordered_map>

namespace mindspore {
namespace graphkernel {
class SparseOpSplit : public opt::Pass {
 public:
  explicit SparseOpSplit() : Pass("sparse_op_split") {}
  ~SparseOpSplit() override = default;
  bool Run(const FuncGraphPtr &graph) override;
};

class MetaOp {
 public:
  MetaOp(size_t dim): dim_(dim), bounds_(2*dim) {}
  MetaOp(const std::vector<int64_t> &bounds): dim_(bounds.size()/2), bounds_(bounds){}
  const std::vector<int64_t>& get_bounds() const {return bounds_;}
  std::vector<int64_t> get_shape() const {
    std::vector<int64_t> shape(dim_);
    for(size_t i=0; i<dim_; ++i){
      shape[i] = bounds_[2*i+1] - bounds_[2*i];
    }
    return shape;
  }
  const int64_t & operator[](int i) const { return bounds_[i];}
  size_t dim() const {return dim_;}
  int64_t size() {
    int64_t size = 1;
    for(size_t i=0; i<dim_; ++i){
      size *= bounds_[2*i+1] - bounds_[2*i];
    }
    return size;
  }
  bool is_legal() {
    for(size_t i=0; i<dim_; ++i){
      if(bounds_[i * 2] < 0 || bounds_[i*2+1] <= bounds_[i*2]) return false;
    }
    return true;
  }
 protected:
  size_t dim_;
  std::vector<int64_t> bounds_;
};

class Cube : public MetaOp {
  friend class Graph;
 public:
  Cube(int64_t left, int64_t right, int64_t top, int64_t bottom, int64_t front, int64_t back)
      : MetaOp({top, bottom, left, right, front, back}), 
        left_(bounds_[2]), right_(bounds_[3]), top_(bounds_[0]), bottom_(bounds_[1]), front_(bounds_[4]), back_(bounds_[5]){}
  Cube(const Cube &cube) : MetaOp(cube.get_bounds()), left_(bounds_[2]), right_(bounds_[3]), top_(bounds_[0]), bottom_(bounds_[1]), front_(bounds_[4]), back_(bounds_[5]){}
  Cube& operator= (const Cube &cube){
    bounds_ = cube.get_bounds();
    return *this;
  }
  ~Cube() {}
  void add_back_by_one() { back_++; }
  void add_bottom_by_one() { bottom_++; }
  int64_t get_left() const { return left_; }
  int64_t get_right() const { return right_; }
  int64_t get_top() const { return top_; }
  int64_t get_bottom() const { return bottom_; }
  int64_t get_front() const { return front_; }
  int64_t get_back() const { return back_; }
  void adjust_by_granularity(const std::vector<int64_t> &granularity, const int64_t &M, const int64_t &N,
                             const int64_t &K) {
    // 由于切出来的块可能不是完整的块，所以需要调整块的边界。（不完整是由于整个大Cube和granularity不能整除造成的）
    left_ *= granularity[1];
    right_ = std::min(right_ * granularity[1], N);
    top_ *= granularity[0];
    bottom_ = std::min(bottom_ * granularity[0], M);
    front_ *= granularity[2];
    back_ = std::min(back_ * granularity[2], K);
  }

  Cube insection_with(const Cube &another) const {
    auto l = std::max<int64_t>(left_, another.left_);
    auto r = std::min<int64_t>(right_, another.right_);
    auto t = std::max<int64_t>(top_, another.top_);
    auto bt = std::min<int64_t>(bottom_, another.bottom_);
    auto f = std::max<int64_t>(front_, another.front_);
    auto bk = std::min<int64_t>(back_, another.back_);

    return Cube(l, r, t, bt, f, bk);
  }

  Cube union_with(const Cube &another) const {
    auto l = std::min<int64_t>(left_, another.left_);
    auto r = std::max<int64_t>(right_, another.right_);
    auto t = std::min<int64_t>(top_, another.top_);
    auto bt = std::max<int64_t>(bottom_, another.bottom_);
    auto f = std::min<int64_t>(front_, another.front_);
    auto bk = std::max<int64_t>(back_, another.back_);

    return Cube(l, r, t, bt, f, bk);
  }

  // bool is_effective_cube() const {
  //   if (right_ <= left_ || left_ < 0) return false;
  //   if (bottom_ <= top_ || top_ < 0) return false;
  //   if (back_ <= front_ || front_ < 0) return false;

  //   return true;
  // }

  friend std::ostream &operator<<(std::ostream &out, const Cube cube) {
    out << "["
        << "left-right:" << cube.left_ << "~" << cube.right_ << ","
        << "top-bottom:" << cube.top_ << "~" << cube.bottom_ << ","
        << "front-back:" << cube.front_ << "~" << cube.back_ << "]";
    return out;
  }

  size_t get_hash_value() {
    hash_value_ = hash_cube();
    return hash_value_;
  }

  static bool less_by_m(const Cube &c1, const Cube &c2) {
    if (c1.top_ < c2.top_) return true;
    if (c1.top_ == c2.top_ && c1.bottom_ < c2.bottom_) return true;
    return false;
  }

  static bool less_by_n(const Cube &c1, const Cube &c2) {
    if (c1.left_ < c2.left_) return true;
    if (c1.left_ == c2.left_ && c1.right_ < c2.right_) return true;
    return false;
  }

 private:
  size_t hash_cube() {
    size_t hash_result = std::hash<std::string>()(std::to_string(left_));
    hash_result += std::hash<std::string>()(std::to_string(right_));
    hash_result += std::hash<std::string>()(std::to_string(top_));
    hash_result += std::hash<std::string>()(std::to_string(bottom_));
    hash_result += std::hash<std::string>()(std::to_string(front_));
    hash_result += std::hash<std::string>()(std::to_string(back_));

    return hash_result;
  }

  int64_t &left_;    // N1
  int64_t &right_;   // N2
  int64_t &top_;     // M1
  int64_t &bottom_;  // M2
  int64_t &front_;   // K1
  int64_t &back_;    // K2
  size_t hash_value_;
};

struct SplitResult {
 public:
  SplitResult() {}
  ~SplitResult() = default;
  std::vector<int64_t> shape_; // (M, N, K)
  std::vector<std::vector<Cube>> meta_ops_list_list_;
  size_t num_output_;
  std::vector<std::vector<int>> to_nth_output_list_;
  std::vector<std::vector<int>> mode_list_;
  std::vector<std::tuple<size_t, size_t, std::vector<uint16_t>>> reorder_index_list_;
  std::vector<int64_t> pads_;  // (pad_M, pad_N, pad_K)
  std::vector<std::vector<size_t>> redundancy_;
};

// 保存 meta-op 的左上角的坐标 
struct coordinate_dim2{
  int64_t pos_m;
  int64_t pos_n;
  coordinate_dim2(int64_t m=0, int64_t n=0){
    pos_m = m; 
    pos_n = n;
  } 
  bool operator < (const coordinate_dim2 & another) const{
    if(pos_m < another.pos_m)
      return true;
    if(pos_m==another.pos_m && pos_n<another.pos_n)
      return true;
    return false;
  }
  coordinate_dim2 operator+(const coordinate_dim2 & another){
    coordinate_dim2 result;
    result.pos_m = pos_m + another.pos_m;
    result.pos_n = pos_n + another.pos_n;
    return result;
  }
};

struct coordinate_dim3{
  int64_t pos_i;
  int64_t pos_j;
  int64_t pos_k;
  coordinate_dim3(int64_t i=0, int64_t j=0, int64_t k=0){
    pos_i = i; 
    pos_j = j;
    pos_k = k;
  } 
  bool operator < (const coordinate_dim3 & another) const{
    if(pos_i < another.pos_i)
      return true;
    if(pos_i==another.pos_i && pos_j<another.pos_j)
      return true;
    if(pos_i==another.pos_i && pos_j==another.pos_j && pos_k<another.pos_k)
      return true;  
    return false;
  }
  coordinate_dim3 operator+(const coordinate_dim3 & another){
    coordinate_dim3 result;
    result.pos_i = pos_i + another.pos_i;
    result.pos_j = pos_j + another.pos_j;
    result.pos_k = pos_k + another.pos_k;
    return result;
  }
};


class Square_Spliter {
 public:
  Square_Spliter(const std::vector<bool> &x1_mask, const std::vector<bool> &x2_mask,
                 const std::vector<bool> &output_mask, const std::vector<int64_t> &shape,
                 const std::vector<int64_t> &granularity, const bool transpose_x1, const bool transpose_x2);
  ~Square_Spliter() {}
  void adjust_granularity(const std::vector<int64_t> &granularity);
  std::pair<int,int> IS_CNN_SPARSE_TYPE(std::vector<std::vector<bool>> &masks);
  void Fill_mask_into_square(std::vector<std::vector<bool>> &cur_mask_temp, 
                         coordinate_dim2 position, int64_t square_size);
  void Fill_Dim3_mask_into_square(std::vector<std::vector<std::vector<bool>>> &Dim3_mask_temp,
                          coordinate_dim3 position, int64_t square_size); 
  void split_by_X1_mask();
  void split_by_X2_mask();
  bool is_dense_mask(const std::vector<std::vector<bool>> &mask);
  // SplitResult split();
  void split(SplitResult &split_result);
  void flatten_meta_list_list();
  std::vector<std::vector<Cube>> split_by_one_mask();
  void no_split();
  void split_by_O_mask();
  void split_by_1data_mask_(const std::vector<std::vector<bool>> &data_1dim_mask, int sparse_type);
  void split_in_3dims_space();
  void Split_By_Reduce_Relation(int sparse_type);
  void fusion_by_kernel_num_lower_imit(size_t min_num_of_cluster);
  void fusion_by_kernel_num_lower_imit(size_t min_num_of_cluster, int max_num_of_reduce);
  void split_by_kernel_num_upper_limit(size_t num_of_cluster);
  void split_by_kernel_num_upper_limit(size_t num_of_cluster, int sparse_type);
  bool No_Reduce_Overlap(Cube & meta_op, std::vector<Cube> &cubes_list, int sparse_type);
  std::vector<std::tuple<size_t, size_t, std::vector<int32_t>>> generate_reorder_index();
  std::tuple<size_t, std::vector<std::vector<int>>, std::vector<std::vector<int>> > assign_meta_ops(const std::vector<std::vector<Cube>> &meta_ops_list_list);
  void show_masks();
  Cube Generater_A_Cube_from_data_space(coordinate_dim2 position, int64_t square_size_1,
                                                      int64_t square_size_2, int sparse_type); 
  Cube Generater_A_Cube_from_X1_input_space(int64_t pos_m, int64_t pos_k, int64_t square_size_row,
                                            int64_t square_size_k);
  Cube Generater_A_Cube_from_X2_input_space(int64_t pos_n, int64_t pos_k, int64_t square_size_line,
                                            int64_t square_size_k);
  Cube Generater_A_Cube_from_output_space(int64_t pos_m, int64_t pos_n, int64_t square_size_row,
                                          int64_t square_size_line);
  Cube Generater_A_Cube_from_3dim_space(int64_t pos_m, int64_t pos_n, int64_t pos_k, int64_t square_size_m,
                                        int64_t square_size_n, int64_t square_size_k);

 private:
  std::vector<std::vector<bool>> X1_mask_;  // M * K
  std::vector<std::vector<bool>> X2_mask_;  // N * K
  std::vector<std::vector<bool>> O_mask_;   // M * N
  std::vector<int64_t> granularity_;        // (M, N, K)
  int64_t min_granularity_;
  // total shape
  int64_t B_;
  int64_t M_;
  int64_t N_;
  int64_t K_;
  // mask shapeGenerateReorderIndex
  int64_t m_;  // m_ = (M_ + granularity[0] - 1)  / granularity[0]
  int64_t n_;  // n_ = (N_ + granularity[1] - 1)  / granularity[1]
  int64_t k_;  // k_ = (K_ + granularity[2] - 1)  / granularity[2]

  std::vector<std::vector<Cube>> cubes_list_list_;
  // std::vector<std::tuple<size_t, size_t, std::vector<int32_t>>> reorder_index_list_;
  std::vector<int64_t> pads_;
};


void SaveMetaOps(const std::string &save_path, const std::vector<std::vector<std::vector<int64_t>>> &meta_ops_list_list,
                 const std::vector<int64_t> &shape, bool transpose_x1 = false, bool transpose_x2 = false,
                 const string &data_type = "float16", bool tensor_core = true);
std::vector<int64_t> GetBatchMatMulShape(const AnfNodePtr &node);
// float profile_for_once(const std::vector<int64_t> shape_with_B);
// float profile_for_once(int64_t batch_size, const std::vector<int64_t> &shape_);

/*
Steps to add a new CNode in FuncGraph:
> cnode = FuncGraph->NewCNode(inputs)
> cnode->set_abstract()
> conde->set_kernel_info()
> FuncGraph->AddNode(cnode)  //sometimes can be ignored?

Steps to create a new subgraph:
> subgraph = std::make_shared<FuncGraph>()
> add some cnodes into subgraph
> subgraph->add_parameter()
> subgraph->set_output()

Steps to call subgraph:
> inputs = {NewValueNode(subgraph), true_inputs}
> then add subgraph as a NewCNode(inputs)
*/

class Replacer{
 public:
  Replacer(const FuncGraphPtr &graph, const AnfNodePtr &node, const SplitResult &split_result):graph_(graph), origin_node_(node), split_result_(split_result){
    type_ = common::AnfAlgo::GetOutputInferDataType(node, 0);
  }
  ~Replacer() {}
  virtual void Replace() = 0;
 protected:
  bool InlineInnerFuncGraph(const FuncGraphPtr &graph);
  void SetCNodeKernelInfo(const CNodePtr &node);
  void SetValueNodeKernelInfo(const ValueNodePtr &node, const TypeId &type);
  std::shared_ptr<kernel::KernelBuildInfo> GenerateKernelBuildInfo(const CNodePtr &node);
  CNodePtr AddCNode(const FuncGraphPtr &graph, const ValueNodePtr &function, const std::vector<AnfNodePtr> &inputs, const abstract::AbstractBasePtr &abstract, const std::unordered_map<std::string, ValuePtr> &attrs = std::unordered_map<std::string, ValuePtr>());
  CNodePtr AddCNodeByFuncGraph(const FuncGraphPtr &main_graph, const FuncGraphPtr &sub_graph, const std::vector<AnfNodePtr> &all_input_nodes);
  CNodePtr AddLoadNode(const FuncGraphPtr &graph, const AnfNodePtr &x1_node, const AnfNodePtr &x2_node);
  AnfNodePtr AddMonadNode();
  CNodePtr AddUpdateState(const FuncGraphPtr &graph, const AnfNodePtr &node1, const AnfNodePtr &node2);
  ValueNodePtr AddZeroNode(const std::vector<int64_t> &shape);
  ValueNodePtr AddIndexValue(std::vector<uint16_t> &index_value);
  
  CNodePtr AddInplaceAssignEx(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &all_input_nodes);
  CNodePtr AddSlice(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &offsets, const std::vector<int64_t> &sizes);
  CNodePtr AddBatchMatMul(const FuncGraphPtr &graph, const CNodePtr &input_x1, const CNodePtr &input_x2, const std::vector<int64_t> &output_shape, bool transpose_x1, bool transpose_x2);
  CNodePtr AddMatMul(const FuncGraphPtr &graph, const CNodePtr &input_x1, const CNodePtr &input_x2, const std::vector<int64_t> &output_shape, bool transpose_x1, bool transpose_x2);
  CNodePtr AddInverseSlice(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, const std::vector<int64_t> &offsets, const std::vector<int64_t> &sizes, int mode);
  CNodePtr AddReshape(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape);
  CNodePtr AddIm2Col(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, const std::vector<int64_t> &pads, const std::vector<int64_t> &strides);
  CNodePtr AddTranspose(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, const std::vector<int64_t> &perm);
  CNodePtr AddReduceSum(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, bool keep_dims, int axis);
  CNodePtr AddBroadcastTo(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape);
  CNodePtr AddReorder(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const AnfNodePtr &index_node, int axis, int granularity);
  CNodePtr AddPad(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &padding_sizes, const std::vector<int64_t> &output_shape);

  // int AssignMetaOps(const std::vector<std::vector<Cube>> &meta_ops_list_list, std::vector<std::vector<int>> &to_nth_output_list, std::vector<std::vector<int>> &mode_list);
  void ProcessOriginCNodeUser(const FuncGraphPtr &graph, const AnfNodePtr &new_output_node, const AnfNodePtr &origin_node);

  FuncGraphPtr graph_;
  AnfNodePtr origin_node_;
  TypeId type_;
  SplitResult split_result_;
};

class SparseBatchMatMulReplacer : public Replacer{
 public:
  SparseBatchMatMulReplacer(const FuncGraphPtr &graph, const AnfNodePtr &node, const SplitResult &split_result);
  ~SparseBatchMatMulReplacer(){}
  virtual void Replace() override;
 protected:
  FuncGraphPtr CreateReduceSumSubgraph();
  FuncGraphPtr CreateSubgraph(size_t nth_graph);
  FuncGraphPtr CreateSubgraphGpu(size_t nth_graph);
  FuncGraphPtr CreateSubgraphAscend(size_t nth_graph);
  AnfNodePtr x1_node_;
  AnfNodePtr x2_node_;
  bool transpose_x1_;
  bool transpose_x2_;
  int64_t B_;
  int64_t M_;
  int64_t N_;
  int64_t K_;
  bool is_ascend_;
};

class SparseConv2DReplacer : public Replacer{
 public:
  SparseConv2DReplacer(const FuncGraphPtr &graph, const AnfNodePtr &node, const SplitResult &split_result);
  ~SparseConv2DReplacer(){}
  virtual void Replace() override;
 protected:
  FuncGraphPtr CreateReduceSumSubgraph();
  FuncGraphPtr CreateSubgraph(size_t index);
  FuncGraphPtr CreateSubgraphGpu(size_t index);
  FuncGraphPtr CreateSubgraphAscend(size_t index);
  AnfNodePtr input_node_;
  AnfNodePtr weight_node_;
  std::vector<int64_t> conv_pads_;
  std::vector<int64_t> conv_strides_;
  std::string sparsity_pattern_;
  bool squeeze_weight_;
  int64_t B_;
  int64_t IH_;
  int64_t IW_;
  int64_t IC_;
  int64_t KH_;
  int64_t KW_;
  int64_t OC_;
  int64_t OH_;
  int64_t OW_;
  int64_t squeeze_IC_;
  int64_t squeeze_OC_;
  int64_t squeeze_KH_;
  int64_t squeeze_KW_;
  
  bool is_ascend_;
};

std::vector<std::tuple<size_t, size_t, std::vector<uint16_t>>> GenerateReorderIndex(std::vector<bool> &X1_mask, std::vector<bool> &X2_mask, std::vector<bool> &O_mask, const std::vector<int64_t> &shape, const std::vector<int64_t> &granularity, bool squeeze_mask);
std::vector<bool> Im2ColForMask(const std::vector<bool> &mask, const std::vector<int64_t> &src_shape, const std::vector<int64_t> &dst_shape, const std::vector<int64_t> &strides, const std::vector<int64_t> &pads);
// void RenderMetaOps(const std::vector<std::vector<std::vector<int64_t>>> &meta_ops_list_list,
//                    const std::vector<int64_t> &shape,
//                    const std::string &rendering_meta_ops_path = "rendering_meta_ops.txt",
//                    const std::string &rendering_result_path = "rendering_meta_ops.jpg");

void ReplaceSparseBatchMatMul(const FuncGraphPtr &graph, const AnfNodePtr &node);
void ReplaceSparseConv2D(const FuncGraphPtr &graph, const AnfNodePtr &node);

}  // namespace graphkernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_SPARSE_OP_SPLIT_H_