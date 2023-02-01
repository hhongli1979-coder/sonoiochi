#include "common/graph_kernel/sparse_op_split.h"

namespace mindspore {
namespace graphkernel {



Square_Spliter::Square_Spliter(const std::vector<bool> &x1_mask, const std::vector<bool> &x2_mask,
                               const std::vector<bool> &output_mask, const std::vector<int64_t> &shape,
                               const std::vector<int64_t> &granularity, const bool transpose_x1,
                               const bool transpose_x2)
    : granularity_(granularity), B_(shape[0]), M_(shape[1]), N_(shape[2]), K_(shape[3]), pads_({0, 0, 0}) {
  m_ = (M_ + granularity[0] - 1) / granularity[0];
  n_ = (N_ + granularity[1] - 1) / granularity[1];
  k_ = (K_ + granularity[2] - 1) / granularity[2];
  if (transpose_x1) {
    X1_mask_.resize(m_);
    for (int64_t i = 0; i < m_; ++i) {
      X1_mask_[i].resize(k_);
      for (int64_t j = 0; j < k_; ++j) {
        X1_mask_[i][j] = x1_mask[j * m_ + i];
      }
    }
  } else {
    for (int64_t i = 0; i < m_; ++i) {
      X1_mask_.push_back(std::vector<bool>(x1_mask.begin() + i * k_, x1_mask.begin() + (i + 1) * k_));
    }
  }

  if (transpose_x2) {
    for (int64_t i = 0; i < n_; ++i) {
      X2_mask_.push_back(std::vector<bool>(x2_mask.begin() + i * k_, x2_mask.begin() + (i + 1) * k_));
    }
  } else {
    X2_mask_.resize(n_);
    for (int64_t i = 0; i < n_; ++i) {
      X2_mask_[i].resize(k_);
      for (int64_t j = 0; j < k_; ++j) X2_mask_[i][j] = x2_mask[j * n_ + i];
    }
  }

  for (int64_t i = 0; i < m_; ++i) {
    O_mask_.push_back(std::vector<bool>(output_mask.begin() + i * n_, output_mask.begin() + (i + 1) * n_));
  }

  // reorder_index_list_ = generate_reorder_index();

  adjust_granularity(granularity);
}
 
void Square_Spliter::adjust_granularity(const std::vector<int64_t> &granularity){
  if(granularity[0]<=0 || granularity[1]<=0 || granularity[2]<=0 ){
    std::cout << "granularity should be above 0. But we get " << granularity[0] << "  "
              << granularity[1] << "  " <<granularity[2] << std::endl;
    exit(-1);  
  }

  const char *device_is_cuda = getenv("CUDA_CORE");
  if (device_is_cuda != nullptr && std::string(device_is_cuda) == "on") {
    min_granularity_ = 1;   //Cuda Core, we approve min granularity as 1
  }else{
    min_granularity_ = 16;  //Cuda Core, we limit min granularity as 16
  }

  if( (granularity[0] &(granularity[0]-1)) !=0 
       &&  granularity[0]%min_granularity_!=0 ){
    std::cout << "granularity[0] = " << granularity[0] 
        << " , which is not power of 2" << std::endl;
    exit(-1);
  }
  if( (granularity[1] &(granularity[1]-1)) !=0 
      &&   granularity[1]%min_granularity_!=0){
    std::cout << "granularity[1] = " << granularity[1] 
        << " , which is not power of 2" << std::endl;
    exit(-1);
  }
  if( (granularity[2] &(granularity[2]-1)) !=0 
      &&  granularity[2]%min_granularity_!=0){
    std::cout << "granularity[1] = " << granularity[2] 
        << " , which is not power of 2" << std::endl;
    exit(-1);
  }

  if(granularity[0] >= min_granularity_ && granularity[1] >= min_granularity_ && 
        granularity[2] >= min_granularity_ ){
    return ;
  }

  int64_t granu_factor_m = std::max(min_granularity_ / granularity[0],int64_t(1));
  int64_t granu_factor_n = std::max(min_granularity_ / granularity[1],int64_t(1));
  int64_t granu_factor_k = std::max(min_granularity_ / granularity[2],int64_t(1));
  int64_t mask_m=X1_mask_.size(), mask_n=X2_mask_.size(), 
          mask_k=X1_mask_[0].size();
  // std::cout <<  " granu_factor_ is  "<< granu_factor_m << "  "
  //           << granu_factor_n << "  " << granu_factor_k << std::endl;
  if(granu_factor_m!=1 || granu_factor_k !=1){
    int64_t new_mask_m = (mask_m - 1 + granu_factor_m) / granu_factor_m;
    int64_t new_mask_k = (mask_k - 1 + granu_factor_k) / granu_factor_k;
    std::vector<std::vector<bool>> X1_mask_adjusted(new_mask_m, 
              std::vector<bool>(new_mask_k, false));
    // std::cout << "adjust granularity X1: " << X1_mask_.size() << " , "
    //           << X1_mask_[0].size() << " -- >"  << X1_mask_adjusted.size() 
    //           << " , " << X1_mask_adjusted[0].size() << std::endl;
    for(int i=0; i<new_mask_m; i++){
      for(int j=0; j<new_mask_k; j++){
        for(int inner_i=0; inner_i<granu_factor_m; inner_i++){
          for(int inner_j=0; inner_j<granu_factor_k; inner_j++){
            if(i*granu_factor_m+inner_i >= int64_t(X1_mask_.size()) || j*granu_factor_k+inner_j >= int64_t(X1_mask_[0].size())) continue;
            X1_mask_adjusted[i][j] = (X1_mask_adjusted[i][j] ||
                X1_mask_[i*granu_factor_m+inner_i][j*granu_factor_k+inner_j]);
          }
        }
      }
    }
    swap(X1_mask_adjusted, X1_mask_);
  }

  if(granu_factor_n!=1 || granu_factor_k !=1){
    int64_t new_mask_n = (mask_n - 1 + granu_factor_n) / granu_factor_n;
    int64_t new_mask_k = (mask_k - 1 + granu_factor_k) / granu_factor_k;
    std::vector<std::vector<bool>> X2_mask_adjusted(new_mask_n, 
              std::vector<bool>(new_mask_k, false));
          
    // std::cout << "adjust granularity X2: " << X2_mask_.size() << " , "
    //           << X2_mask_[0].size() << " -- >"  << X2_mask_adjusted.size() 
    //           << " , " << X2_mask_adjusted[0].size() << std::endl;
    for(int i=0; i<new_mask_n; i++){
      for(int j=0; j<new_mask_k; j++){
        for(int inner_i=0; inner_i<granu_factor_n; inner_i++){
          for(int inner_j=0; inner_j<granu_factor_k; inner_j++){
            if(i*granu_factor_n+inner_i >= int64_t(X2_mask_.size()) || j*granu_factor_k+inner_j >= int64_t(X2_mask_[0].size())) continue;
            X2_mask_adjusted[i][j] = ( X2_mask_adjusted[i][j]  ||
                X2_mask_[i*granu_factor_n+inner_i][j*granu_factor_k+inner_j]);
          }
        }
      }
    }
    swap(X2_mask_adjusted, X2_mask_);
  }

  if(granu_factor_m!=1 || granu_factor_n !=1){
    int64_t new_mask_m = (mask_m - 1 + granu_factor_m) / granu_factor_m;
    int64_t new_mask_n = (mask_n - 1 + granu_factor_n) / granu_factor_n;
    std::vector<std::vector<bool>> O_mask_adjusted(new_mask_m, 
              std::vector<bool>(new_mask_n, false));
    // std::cout << "adjust granularity Output: " << O_mask_.size() << " , "
    //           << O_mask_[0].size() << " -- >"  << O_mask_adjusted.size() 
    //           << " , " << O_mask_adjusted[0].size() << std::endl;
    for(int i=0; i<new_mask_m; i++){
      for(int j=0; j<new_mask_n; j++){
        for(int inner_i=0; inner_i<granu_factor_m; inner_i++){
          for(int inner_j=0; inner_j<granu_factor_n; inner_j++){
            if(i*granu_factor_m+inner_i >= int64_t(O_mask_.size()) || j*granu_factor_n+inner_j >= int64_t(O_mask_[0].size())) continue;
            O_mask_adjusted[i][j] = (O_mask_adjusted[i][j]  ||
                O_mask_[i*granu_factor_m+inner_i][j*granu_factor_n+inner_j]);
          }
        }
      }
    }
    swap(O_mask_adjusted, O_mask_);
  }

  // change the granularity, for later use;
  granularity_[0] = std::max(granularity[0], min_granularity_);
  granularity_[1] = std::max(granularity[1], min_granularity_);
  granularity_[2] = std::max(granularity[2], min_granularity_);
  
  m_ = (M_ + granularity_[0] - 1) / granularity_[0];
  n_ = (N_ + granularity_[1] - 1) / granularity_[1];
  k_ = (K_ + granularity_[2] - 1) / granularity_[2];

  pads_.resize(3);
  pads_[0] = m_ * granularity_[0] - M_;
  pads_[1] = n_ * granularity_[1] - N_;
  pads_[2] = k_ * granularity_[2] - K_;
  // std::cout << "pads = (" << pads_[0] << ", " << pads_[1] << ", " << pads_[2] << ")" << std::endl;

  M_ = m_ * granularity_[0];
  N_ = n_ * granularity_[1];
  K_ = k_ * granularity_[2];
}

// When there is only 3 valid meta-op in a square, 
// we fill the remaining 1 meta-op in the first step of split() method
// Because we prefer square compared with rectangle
void Square_Spliter::Fill_mask_into_square(std::vector<std::vector<bool>> &cur_mask_temp, 
                         coordinate_dim2 position, int64_t square_size) {
  for (int64_t i = position.pos_m; i < position.pos_m + square_size; i++) {
    for (int64_t j = position.pos_n; j < position.pos_n + square_size; j++) {
      cur_mask_temp[i][j] = true;
    }
  }
}

void Square_Spliter::Fill_Dim3_mask_into_square(std::vector<std::vector<std::vector<bool>>> &Dim3_mask_temp,
                          coordinate_dim3 position, int64_t square_size) {
  for (int64_t i = position.pos_i; i < position.pos_i + square_size; i++) {
    for (int64_t j = position.pos_j; j < position.pos_j + square_size; j++){
      for (int64_t k = position.pos_k; k < position.pos_k + square_size; k++){ 
        Dim3_mask_temp[i][j][k] = true;
      }
    }
  } 
}

std::pair<int,int> Square_Spliter::IS_CNN_SPARSE_TYPE(std::vector<std::vector<bool>> &masks){
  // CNN 的 channel-wise 和 filter-wise 的稀疏经过reorder之后，dense部分都会集中在mask的左上部分
  // row_res 累积每一行的 mask-value 的和
  std::vector<int>  row_res;
  for(auto &row_mask : masks){
    row_res.push_back( accumulate(row_mask.begin(), row_mask.end(),0)  );
  }

  //判断 mask[i][0]==1 的连续的行数
  int previous_=row_res[0];
  size_t continue_row= (previous_!=0);
  bool has_seen_zero = (previous_==0);
  for(size_t i=1; i<row_res.size(); i++){
    if(row_res[i] != previous_){
      if(row_res[i]==0 && !has_seen_zero){
        has_seen_zero=true;
        previous_ =0;
        continue;
      }
      else{
        // 含有 mask-value>0 的行数并不连续，not CNN_SPARSE_TYPE，return
        return {-1, -1};
      }
    }
    else{ // row_res[i] == previous_
      if(row_res[i]!=0){
        continue_row++;
      }
    }
  }

  //第一行的连续 mask[0][j]==1 的列数
  size_t continue_line=0;
  for(size_t j=0; j<masks[0].size(); j++){
    if(masks[0][j]!=0){
      continue_line++;
    }
    else{
      break;
    }
  }

  // 判断mask[0->continue_row][0->continue_line]是否全1
  for(size_t i=0; i<continue_row; i++){
    for(size_t j=0; j<continue_line; j++){
      if(masks[i][j]==0){
        return {-1,-1};
      }
    }
    //判断其余位置mask-value是否全0
    for(size_t j=continue_line; j<masks[i].size(); j++){
      if(masks[i][j]!=0){
        return {-1,-1};
      }
    }
  }

  std::cout << "IS_CNN_SPARSE_TYPE" << std::endl;
  return {continue_row, continue_line};

}


void Square_Spliter::split_by_X1_mask() {
  // sparse_type=1, means X1_input sparse.
  auto continue_row_line = IS_CNN_SPARSE_TYPE(X1_mask_);
  if( continue_row_line.first !=-1 ){
    cubes_list_list_.clear();
    std::vector<Cube> cubes_list;
    cubes_list.push_back(Generater_A_Cube_from_data_space(coordinate_dim2(0, 0), continue_row_line.first,
                                                                continue_row_line.second, 1));
    cubes_list_list_.push_back(cubes_list);
    return;
  }

  // Not CNN_SPARSE_TYPE
  split_by_1data_mask_(X1_mask_, 1);

  Split_By_Reduce_Relation(1);
  split_by_kernel_num_upper_limit(40, 1);
  fusion_by_kernel_num_lower_imit(30,0);

  // std::cout << cubes_list_list_.size() << " kernels got:\n";
}

void Square_Spliter::split_by_X2_mask() {
  // sparse_type=2, means X2_input sparse.
  auto continue_row_line = IS_CNN_SPARSE_TYPE(X2_mask_);
  if( continue_row_line.first !=-1 ){
    cubes_list_list_.clear();
    std::vector<Cube> cubes_list;
    cubes_list.push_back(Generater_A_Cube_from_data_space(coordinate_dim2(0, 0), continue_row_line.first,
                                                                continue_row_line.second, 2));
    cubes_list_list_.push_back(cubes_list);
    return;
  }
  // Not CNN_SPARSE_TYPE
  split_by_1data_mask_(X2_mask_, 2);

  Split_By_Reduce_Relation(2);
  split_by_kernel_num_upper_limit(40, 2);
  fusion_by_kernel_num_lower_imit(30,0);
  // std::cout << cubes_list_list_.size() << " kernels got:\n";
}

bool Square_Spliter::is_dense_mask(const std::vector<std::vector<bool>> &mask) {
  for (size_t i = 0; i < mask.size(); ++i) {
    for (size_t j = 0; j < mask[i].size(); ++j) {
      if (!mask[i][j]) {
        return false;
      }
    }
  }
  return true;
}

void Square_Spliter::show_masks() {
  // Print masks on console
  std::cout << "X1_mask=(" << m_ << "," << k_ << ")\n";
  for (size_t i = 0; i < X1_mask_.size(); ++i) {
    for (size_t j = 0; j < X1_mask_[i].size(); ++j) std::cout << X1_mask_[i][j];
    std::cout << "\n";
  }
  std::cout << "--------------------------\n";

  std::cout << "X2_mask=(" << n_ << "," << k_ << ")\n";
  for (size_t i = 0; i < X2_mask_.size(); ++i) {
    for (size_t j = 0; j < X2_mask_[i].size(); ++j) std::cout << X2_mask_[i][j];
    std::cout << "\n";
  }
  std::cout << "--------------------------\n";

  std::cout << "O_mask=(" << m_ << "," << n_ << ")\n";
  for (size_t i = 0; i < O_mask_.size(); ++i) {
    for (size_t j = 0; j < O_mask_[i].size(); ++j) std::cout << O_mask_[i][j];
    std::cout << "\n";
  }
  std::cout << "--------------------------\n";
}


std::tuple<size_t, std::vector<std::vector<int>>, std::vector<std::vector<int>> > Square_Spliter::assign_meta_ops(const std::vector<std::vector<Cube>> &meta_ops_list_list){
  std::vector<std::vector<int>> to_nth_output_list(meta_ops_list_list.size());
  std::vector<std::vector<int>> mode_list(meta_ops_list_list.size());

  std::vector<std::vector<std::pair<size_t, size_t>>> assign_table(1);
  for(size_t i=0; i<meta_ops_list_list.size(); ++i){
    to_nth_output_list[i].resize(meta_ops_list_list[i].size());
    mode_list[i].resize(meta_ops_list_list[i].size());

    for(size_t j=0; j<meta_ops_list_list[i].size(); ++j){
      // std::cout << "i=" << i << ", j=" << j << std::endl;
      int target_nth_output = assign_table.size();
      for(size_t nth_output=0; nth_output<assign_table.size(); ++nth_output){
        /*
        status = 0: no overlap
        status = 1: only overlap with meta_op in another kernel
        status = 2: overlap with meta_op in same kernel, which is illegal
        */
        int status = 0; 
        for(const auto &[kernel_id, meta_op_id]: assign_table[nth_output]){
          Cube insection_cube = meta_ops_list_list[i][j].insection_with(meta_ops_list_list[kernel_id][meta_op_id]);
          // std::cout << insection_cube << std::endl;
          if(insection_cube.get_left() < insection_cube.get_right() && insection_cube.get_top() < insection_cube.get_bottom()){
            if(kernel_id != i){
              status = 1;
            }else{
              status = 2;
              break;
            }
          }
        }
        // std::cout << "nth_output=" << nth_output << ", status=" << status << std::endl;
        if(status == 0){
          assign_table[nth_output].push_back({i, j});
          to_nth_output_list[i][j] = nth_output;
          mode_list[i][j] = 0;
          target_nth_output = -1;
          // std::cout << "mode = 0, insert to " << nth_output << "th output" << std::endl;
          break;
        }else if(status == 1){
          target_nth_output = nth_output;
        }
      }
      if(target_nth_output < 0) continue;
      if(target_nth_output == static_cast<int>(assign_table.size())){
        assign_table.resize(target_nth_output + 1);
        assign_table[target_nth_output].push_back({i, j});
        to_nth_output_list[i][j] = target_nth_output;
        mode_list[i][j] = 0;
        // std::cout << "mode = 0, insert to " << target_nth_output << "th output (new)" << std::endl;
      }else{
        assign_table[target_nth_output].push_back({i, j});
        to_nth_output_list[i][j] = target_nth_output;
        mode_list[i][j] = 1;
        // std::cout << "mode = 1, insert to " << target_nth_output << "th output" << std::endl;
      }
    }
  }

  size_t num_output = assign_table.size();
  return std::make_tuple(num_output, to_nth_output_list, mode_list);
}

void Square_Spliter::split(SplitResult &split_result) {
  bool x1_flag = is_dense_mask(X1_mask_);
  bool x2_flag = is_dense_mask(X2_mask_);
  bool o_flag = is_dense_mask(O_mask_);

  if (x1_flag && x2_flag && !o_flag) {
    split_by_O_mask();
  } else if (x1_flag && o_flag && !x2_flag) {
    split_by_X2_mask();
  } else if (x2_flag && o_flag && !x1_flag) {
    split_by_X1_mask();
  } else if (x2_flag && o_flag && x1_flag) {
    no_split();
  } else {
    split_in_3dims_space();
  }

  // store infos into split_result for debug and visualization
  size_t num_output;
  std::vector<std::vector<int>> to_nth_output_list;
  std::vector<std::vector<int>> mode_list;
  std::tie(num_output, to_nth_output_list, mode_list) = assign_meta_ops(cubes_list_list_);
  split_result.meta_ops_list_list_ = cubes_list_list_;
  split_result.num_output_ = num_output;
  split_result.to_nth_output_list_ = to_nth_output_list;
  split_result.mode_list_ = mode_list;
  // split_result.reorder_index_list_ = reorder_index_list_;
  split_result.pads_ = pads_;
}

void Square_Spliter::no_split() {
  std::vector<Cube> cubes_list;
  cubes_list.push_back(Cube(0, N_, 0, M_, 0, K_));
  cubes_list_list_.push_back(cubes_list);
}

void Square_Spliter::split_by_O_mask() {
  // sparse_type=3, means output sparse.
  split_by_1data_mask_(O_mask_, 3);

  split_by_kernel_num_upper_limit(40, 3);
  fusion_by_kernel_num_lower_imit(30);
}


void Square_Spliter::split_by_1data_mask_(const std::vector<std::vector<bool>> &data_1dim_mask, int sparse_type){
  std::vector<std::vector<bool>> cur_mask_temp(data_1dim_mask);
  std::map<coordinate_dim2, bool> prev_map, next_map, next_map_raw_2x1, next_map_line_1x2;
  std::map<coordinate_dim2, int>  next_map_pos;
  std::stack<std::map<coordinate_dim2, bool>> stk;
  std::stack<coordinate_dim2> stk_square_size;
  coordinate_dim2 position;
  int64_t square_size_row, square_size_line, square_size;
  int64_t len_1 = 0, len_2 = 0;
  switch (sparse_type) {
    case 1:
      len_1 = m_;
      len_2 = k_;
      break;
    case 2:
      len_1 = n_;
      len_2 = k_;
      break;
    case 3:
      len_1 = m_;
      len_2 = n_;
      break;
  }

  // Segmentation into (1*1) meta-op;
  for (int64_t i = 0; i < len_1; i++) {
    for (int64_t j = 0; j < len_2; j++) {
      if (data_1dim_mask[i][j]) {
        prev_map[coordinate_dim2(i, j)] = true;
      }
    }
  }


  // At first step, we only tackle Squares  but not rectangles
  // At this step, we do not actually cut out the meta-op, 
  // but fill the missing corners of the square meta-op
  stk.push(prev_map);
  //we store the length of the current meta-op
  stk_square_size.push(coordinate_dim2(1,1));

  while (!stk.empty()) {
    prev_map = stk.top();
    stk.pop();
    // the length of the current square meta-op
    square_size = stk_square_size.top().pos_m;
    stk_square_size.pop();
    for (auto &x : prev_map) {
      if (!x.second) continue;
      position = x.first;
      // 2*2 中附近的四个点都存在valid meta-op，可以从 1*1 --> 2*2
      /*  
      1 1
      1 1
      */
      if (prev_map.find(coordinate_dim2(position.pos_m, position.pos_n + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim2(position.pos_m, position.pos_n + square_size)] &&
          prev_map.find(coordinate_dim2(position.pos_m + square_size, position.pos_n)) != prev_map.end() &&
          prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n)] &&
          prev_map.find(coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)]) {
        next_map_pos[position] = 1;  // 1 代表4个角都有
        next_map[position] = true;
        prev_map[position] = false;
        prev_map[coordinate_dim2(position.pos_m, position.pos_n + square_size)] = false;
        prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n)] = false;
        prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)] = false;
      }
    }  //以下四种涵盖了一个 2*2 方形的3个角
    for (auto &x : prev_map) {
      if (!x.second) continue;
      position = x.first;
      /*  
      1 1
      1 0
      */
      if (prev_map.find(coordinate_dim2(position.pos_m, position.pos_n + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim2(position.pos_m, position.pos_n + square_size)] &&
          prev_map.find(coordinate_dim2(position.pos_m + square_size, position.pos_n)) != prev_map.end() &&
          prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n)]) {
        next_map_pos[position] = 2;  //2 代表 右下角没有
        next_map[position] = true;
        prev_map[position] = false;
        prev_map[coordinate_dim2(position.pos_m, position.pos_n + square_size)] = false;
        prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n)] = false;
        Fill_mask_into_square(cur_mask_temp, 
            coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size), square_size);
      }
      /*  
      1 0
      1 1
      */ 
      else if (prev_map.find(coordinate_dim2(position.pos_m + square_size, position.pos_n)) != prev_map.end() &&
                  prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n)] &&
                  prev_map.find(coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)) != prev_map.end() &&
                  prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)]) {
        next_map_pos[position] = 3;  //3 代表 右上角没有
        next_map[position] = true;
        prev_map[position] = false;
        prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n)] = false;
        prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)] = false;
        Fill_mask_into_square(cur_mask_temp, 
            coordinate_dim2(position.pos_m, position.pos_n + square_size), square_size);
      } 
      /*  
      1 1
      0 1
      */
      else if (prev_map.find(coordinate_dim2(position.pos_m, position.pos_n + square_size)) != prev_map.end() &&
                  prev_map[coordinate_dim2(position.pos_m, position.pos_n + square_size)] &&
                  prev_map.find(coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)) != prev_map.end() &&
                  prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)]) {
        next_map_pos[position] = 4; ////4 代表 左下角没有
        next_map[position] = true;
        prev_map[position] = false;
        prev_map[coordinate_dim2(position.pos_m, position.pos_n + square_size)] = false;
        prev_map[coordinate_dim2(position.pos_m + square_size, position.pos_n + square_size)] = false;
        Fill_mask_into_square(cur_mask_temp, 
            coordinate_dim2(position.pos_m + square_size, position.pos_n), square_size);
      } 
      /*  
      0 1
      1 1
      */
      else if (prev_map.find(coordinate_dim2(position.pos_m - square_size, position.pos_n)) != prev_map.end() &&
                  prev_map[coordinate_dim2(position.pos_m - square_size, position.pos_n)] &&
                  prev_map.find(coordinate_dim2(position.pos_m, position.pos_n - square_size)) != prev_map.end() &&
                  prev_map[coordinate_dim2(position.pos_m, position.pos_n - square_size)]) {
        if( prev_map.find(coordinate_dim2(position.pos_m - square_size, position.pos_n- square_size)) != prev_map.end() &&
            !prev_map[coordinate_dim2(position.pos_m- square_size, position.pos_n- square_size)] ){
          continue;
        }
        next_map_pos[position] = 5;  //5 代表左上角没有
        next_map[coordinate_dim2(position.pos_m - square_size, position.pos_n - square_size)] = true;
        prev_map[position] = false;
        prev_map[coordinate_dim2(position.pos_m - square_size, position.pos_n)] = false;
        prev_map[coordinate_dim2(position.pos_m, position.pos_n - square_size)] = false;
        Fill_mask_into_square(cur_mask_temp, 
            coordinate_dim2(position.pos_m - square_size, position.pos_n - square_size), square_size);
      }
    }

    // for the next iteration
    if (next_map.size() != 0) {
      stk.push(next_map);
      stk_square_size.push(coordinate_dim2(square_size*2, square_size*2));
    }
    next_map.clear();
    prev_map.clear();
    next_map_pos.clear();
  }

  
  // Prepare the mask for the second step
  for (int64_t i = 0; i < len_1; i++) {
    for (int64_t j = 0; j < len_2; j++) {
      if (cur_mask_temp[i][j]) {
        prev_map[coordinate_dim2(i, j)] = true;
      }
    }
  }
  while(!stk_square_size.empty()){
    stk_square_size.pop();
  }
  stk.push(prev_map);
  stk_square_size.push(coordinate_dim2(1,1));

  // we limit the max length of meta-op
  const int64_t max_meta_op_len=8;
  // At second step, we actually start to cut out the meta-op, 
  while (!stk.empty()) {
    prev_map = stk.top();
    stk.pop();
    // the length,width of the current rectangle meta-op
    square_size_row = stk_square_size.top().pos_m;
    square_size_line = stk_square_size.top().pos_n;
    stk_square_size.pop();

    // 限制 meta-op 的最大长宽
    // 如果 meta-op 的长宽达到预定阈值，则结束当前这一轮的迭代，直接放到对应的 meta-op 集合里。
    if(square_size_row>=max_meta_op_len || square_size_line>=max_meta_op_len*2){
      std::vector<Cube> cubes_list;
      for (auto &x : prev_map) {
        if (x.second) {
          cubes_list.push_back(Generater_A_Cube_from_data_space(x.first, square_size_row,
                                                                square_size_line, sparse_type));
        }
      }
      if (cubes_list.size() != 0) 
        cubes_list_list_.push_back(cubes_list);
      next_map_raw_2x1.clear();
      next_map_line_1x2.clear();
      next_map.clear();
      prev_map.clear();
      continue;
    }

    for (auto &x : prev_map) {
      if (!x.second) continue;
      position = x.first;
      // 2*2 中附近的四个点都存在valid meta-op，可以从 1*1 --> 2*2
      /*  
      1 1
      1 1
      */ 
      if (prev_map.find(coordinate_dim2(0,square_size_line) + position) != prev_map.end() &&
          prev_map[coordinate_dim2(0,square_size_line) + position] &&
          prev_map.find(coordinate_dim2(square_size_row, 0) + position) != prev_map.end() &&
          prev_map[coordinate_dim2(square_size_row, 0) + position] &&
          prev_map.find(coordinate_dim2(square_size_row,square_size_line) + position) != prev_map.end() &&
          prev_map[coordinate_dim2(square_size_row,square_size_line) + position]) {
        next_map[position] = true;
        next_map_pos[position] = 1;  
        prev_map[position] = false;
        prev_map[coordinate_dim2(0,square_size_line) + position] = false;
        prev_map[coordinate_dim2(square_size_row, 0) + position] = false;
        prev_map[coordinate_dim2(square_size_row,square_size_line) + position] = false;
      }
    }  //以下四种涵盖了一个方形的3个角
    for (auto &x : prev_map) {
      if (!x.second) continue;
      position = x.first;
      /*  
      1 1
      1 0
      */ 
      if (prev_map.find(coordinate_dim2(0,square_size_line) + position) != prev_map.end() &&
          prev_map[coordinate_dim2(0,square_size_line) + position] &&
          prev_map.find(coordinate_dim2(square_size_row, 0) + position) != prev_map.end() &&
          prev_map[coordinate_dim2(square_size_row, 0) + position]) {
        next_map[position] = true;
        next_map_pos[position] = 2; 
        prev_map[position] = false;
        prev_map[coordinate_dim2(0,square_size_line) + position] = false;
        prev_map[coordinate_dim2(square_size_row, 0) + position] = false;
      } 
      /*  
      1 0
      1 1
      */ 
      else if (prev_map.find(coordinate_dim2(square_size_row, 0) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(square_size_row, 0) + position] &&
                  prev_map.find(coordinate_dim2(square_size_row,square_size_line) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(square_size_row,square_size_line) + position]) {
        next_map[position] = true;
        next_map_pos[position] = 3; 
        prev_map[position] = false;
        prev_map[coordinate_dim2(square_size_row, 0) + position] = false;
        prev_map[coordinate_dim2(square_size_row,square_size_line) + position] = false;
      } 
      /*  
      1 1
      0 1
      */ 
      else if (prev_map.find(coordinate_dim2(0,square_size_line) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(0,square_size_line) + position] &&
                  prev_map.find(coordinate_dim2(square_size_row,square_size_line) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(square_size_row,square_size_line) + position]) {
        next_map[position] = true;
        next_map_pos[position] = 4; 
        prev_map[position] = false;
        prev_map[coordinate_dim2(0,square_size_line) + position] = false;
        prev_map[coordinate_dim2(square_size_row,square_size_line) + position] = false;
      } 
      /*  
      0 1
      1 1
      */ 
      else if (prev_map.find(coordinate_dim2(-square_size_row,0) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(-square_size_row,0) + position] &&
                  prev_map.find(coordinate_dim2(0, -square_size_line) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(0, -square_size_line) + position]) {
        if( prev_map.find(coordinate_dim2(position.pos_m - square_size_row, position.pos_n- square_size_line)) != prev_map.end() &&
            !prev_map[coordinate_dim2(position.pos_m- square_size_row, position.pos_n- square_size_line)] ){
          continue;
        }
        next_map[coordinate_dim2(position.pos_m-square_size_row, position.pos_n-square_size_line)] = true;
        next_map_pos[position] = 5; 
        prev_map[position] = false;
        prev_map[coordinate_dim2(-square_size_row,0) + position] = false;
        prev_map[coordinate_dim2(0, -square_size_line) + position] = false;
      }
    }


    // this step, 我们扩展 1*2 和 2*1 的矩形
    for (auto &x : prev_map) {
      if (!x.second) continue;
      position = x.first;
      // output sparsity 里，我们优先 2*1
      if(sparse_type==3){
        if (prev_map.find(coordinate_dim2(square_size_row, 0) + position) != prev_map.end() &&
            prev_map[coordinate_dim2(square_size_row, 0) + position]) {
          prev_map[position] = false;
          prev_map[coordinate_dim2(square_size_row, 0) + position] = false;
          next_map_raw_2x1[position] = true;
        } else if (prev_map.find(coordinate_dim2(0,square_size_line) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(0,square_size_line) + position]) {
          prev_map[position] = false;
          prev_map[coordinate_dim2(0,square_size_line) + position] = false;
          next_map_line_1x2[position] = true;
        }
      }
      // output sparsity 里，我们优先 1*2,因为此时第二维是reduce axis
      else {
        if (prev_map.find(coordinate_dim2(0,square_size_line) + position) != prev_map.end() &&
                  prev_map[coordinate_dim2(0,square_size_line) + position]) {
          prev_map[position] = false;
          prev_map[coordinate_dim2(0,square_size_line) + position] = false;
          next_map_line_1x2[position] = true;
        }
        else if (prev_map.find(coordinate_dim2(square_size_row, 0) + position) != prev_map.end() &&
            prev_map[coordinate_dim2(square_size_row, 0) + position]) {
          prev_map[position] = false;
          prev_map[coordinate_dim2(square_size_row, 0) + position] = false;
          next_map_raw_2x1[position] = true;
        }
      }
    }

    // 如果某种大小的meta-op的个数少于3个，我们回退其成为更小的meta-op，
    // 以增加同种meta-op的个数，增大并行度
    if(next_map_pos.size() <= 3){
      auto iter = next_map_pos.begin();
      while(iter != next_map_pos.end()) {
        auto position = iter->first;
        auto type = iter->second;
        prev_map[position] = true;
        
        switch (type){
          case 1: 
            prev_map[coordinate_dim2(0,square_size_line) + position] = true;
            prev_map[coordinate_dim2(square_size_row, 0) + position] = true;
            prev_map[coordinate_dim2(square_size_row,square_size_line) + position] = true;
            break;
          case 2:
            prev_map[coordinate_dim2(0,square_size_line) + position] = true;
            prev_map[coordinate_dim2(square_size_row, 0) + position] = true;
            break;
          case 3:
            prev_map[coordinate_dim2(square_size_row, 0) + position] = true;
            prev_map[coordinate_dim2(square_size_row,square_size_line) + position] = true;
            break;
          case 4:
            prev_map[coordinate_dim2(0,square_size_line) + position] = true;
            prev_map[coordinate_dim2(square_size_row,square_size_line) + position] = true;
            break;
          case 5:
            prev_map[coordinate_dim2(0, -square_size_line) + position] = true;
            prev_map[coordinate_dim2(-square_size_row,0) + position] = true;
            break;
        }
        iter++;
      }
      next_map_pos.clear();
      next_map.clear();
    }

    // 如果某种大小的meta-op的个数少于3个，我们回退其成为更小的meta-op，
    if(next_map_raw_2x1.size()<=3){
      auto iter = next_map_raw_2x1.begin();
      while(iter != next_map_raw_2x1.end()) {
        auto position = iter->first;
        prev_map[position] = true;
        prev_map[coordinate_dim2(square_size_row, 0) + position] = true;
        iter++;
      }
      next_map_raw_2x1.clear();
    }

    // 如果某种大小的meta-op的个数少于3个，我们回退其成为更小的meta-op，
    if(next_map_line_1x2.size()<=3){
      auto iter = next_map_line_1x2.begin();
      while(iter != next_map_line_1x2.end()) {
        auto position = iter->first;
        prev_map[position] = true;
        prev_map[coordinate_dim2(0,square_size_line) + position] = true;
        iter++;
      }
      next_map_line_1x2.clear();
    }

    // 将这一轮的 meta-op 放入结果对应的 list 里
    std::vector<Cube> cubes_list;
    for (auto &x : prev_map) {
      if (x.second) {
        cubes_list.push_back(Generater_A_Cube_from_data_space(x.first, square_size_row,
                                                              square_size_line, sparse_type));
      }
    }
    if (cubes_list.size() != 0) cubes_list_list_.push_back(cubes_list);

    // prepare for the next iteration
    if (next_map_raw_2x1.size() != 0) {
      stk.push(next_map_raw_2x1);
      stk_square_size.push(coordinate_dim2(square_size_row*2, square_size_line));
    }
    if (next_map_line_1x2.size() != 0) {
      stk.push(next_map_line_1x2);
      stk_square_size.push(coordinate_dim2(square_size_row, square_size_line*2));
    }
    if (next_map.size() != 0) {
      stk.push(next_map);
      stk_square_size.push(coordinate_dim2(square_size_row*2, square_size_line*2));
    }

    next_map_raw_2x1.clear();
    next_map_line_1x2.clear();
    next_map_pos.clear();
    next_map.clear();
    prev_map.clear();

  }

}


void Square_Spliter::split_in_3dims_space() {
  // Initialize the Dim3_mask
  std::vector<std::vector<std::vector<bool>>> Dim3_mask(m_, X2_mask_);
  for (int64_t i = 0; i < m_; i++) {
    for (int64_t j = 0; j < n_; j++) {
      for (int64_t k = 0; k < k_; k++) {
        Dim3_mask[i][j][k] = (X1_mask_[i][k] && Dim3_mask[i][j][k]);
      }
    }
  }
  for (int64_t i = 0; i < m_; i++) {
    for (int64_t j = 0; j < n_; j++) {
      for (int64_t k = 0; k < k_; k++) {
        Dim3_mask[i][j][k] = (O_mask_[i][j] && Dim3_mask[i][j][k]);
      }
    }
  }
  std::vector<std::vector<std::vector<bool>>> Dim3_mask_temp(Dim3_mask);

  std::map<coordinate_dim3, bool> prev_map, next_map, next_map_2x1x1, next_map_1x2x1, next_map_1x1x2;
  std::stack<std::map<coordinate_dim3, bool>> stk;
  std::stack<coordinate_dim3> stk_square_size;
  int64_t pos_m, pos_n, pos_k, square_size_i, square_size_j, square_size_k, square_size;

  for (int64_t i = 0; i < m_; i++) {
    for (int64_t j = 0; j < n_; j++) {
      for (int64_t k = 0; k < k_; k++) {
        if (Dim3_mask[i][j][k]) {
          prev_map[coordinate_dim3(i, j, k)] = true;
        }
      }
    }
  }
  stk.push(prev_map);
  stk_square_size.push(coordinate_dim3(1,1,1));

  // At first step, we only tackle Squares  but not rectangles
  // At this step, we do not actually cut out the meta-op, 
  // but fill the missing corners of the square meta-op
  while (!stk.empty()) {
    prev_map = stk.top();
    stk.pop();
    square_size = stk_square_size.top().pos_i;
    stk_square_size.pop();

    //以下情形涵盖了一个大一倍方块的8个角
    for (auto &x : prev_map) {
      if (!x.second)  // if it has been merged
        continue;
      pos_m = x.first.pos_i;
      pos_n = x.first.pos_j;
      pos_k = x.first.pos_k;
      if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size, pos_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size, pos_n, pos_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k)] &&
          prev_map.find(coordinate_dim3(pos_m, pos_n, pos_k + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size)] &&
          prev_map.find(coordinate_dim3(pos_m, pos_n + square_size, pos_k + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k + square_size)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size, pos_n, pos_k + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k + square_size)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k + square_size)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k + square_size)]) {
        next_map[coordinate_dim3(pos_m, pos_n, pos_k)] = true;

        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k + square_size)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k + square_size)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k + square_size)] = false;
      }
    }

    //以下涵盖了一个大一倍方块的数量大于（merge_to_2x2x2_threshold=6）的结果，但要求新的2x2x2的大方块的左上角必须有小方块
    const int merge_to_2x2x2_threshold = 6;
    for (auto &x : prev_map) {
      if (!x.second) continue;
      pos_m = x.first.pos_i;
      pos_n = x.first.pos_j;
      pos_k = x.first.pos_k;
      int num_of_small_metaops = 1;
      if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size, pos_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size, pos_n, pos_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m, pos_n, pos_k + square_size)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size, pos_k + square_size)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k + square_size)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size, pos_n, pos_k + square_size)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k + square_size)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k + square_size)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k + square_size)])
          num_of_small_metaops++;
        else
          continue;
      }

      if (num_of_small_metaops >= merge_to_2x2x2_threshold) {
        next_map[coordinate_dim3(pos_m, pos_n, pos_k)] = true;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n, pos_k + square_size)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size, pos_k + square_size)] = false;
        prev_map[coordinate_dim3(pos_m + square_size, pos_n + square_size, pos_k + square_size)] = false;
        Fill_Dim3_mask_into_square(Dim3_mask_temp, coordinate_dim3(pos_m, pos_n, pos_k), square_size);
      }
    }

    if (next_map.size() != 0) {
      stk.push(next_map);
      stk_square_size.push(coordinate_dim3(square_size*2, square_size*2, square_size*2));
    }
    next_map.clear();
    prev_map.clear();
  }

  // Prepare the mask for the second step
  for (int64_t i = 0; i < m_; i++) {
    for (int64_t j = 0; j < n_; j++) {
      for (int64_t k = 0; k < k_; k++) {
        if (Dim3_mask_temp[i][j][k]) {
          prev_map[coordinate_dim3(i, j, k)] = true;
        }
      }
    }
  }
  stk.push(prev_map);
  while(!stk_square_size.empty()){
    stk_square_size.pop();
  }
  stk_square_size.push(coordinate_dim3(1,1,1));

  // At second step, we actually start to cut out the meta-op, 
  while (!stk.empty()) {
    prev_map = stk.top();
    stk.pop();
    square_size_i = stk_square_size.top().pos_i;
    square_size_j = stk_square_size.top().pos_j;
    square_size_k = stk_square_size.top().pos_k;
    stk_square_size.pop();

    //以下情形涵盖了一个大一倍方块的8个角
    for (auto &x : prev_map) {
      if (!x.second)  // if it has been merged
        continue;
      pos_m = x.first.pos_i;
      pos_n = x.first.pos_j;
      pos_k = x.first.pos_k;
      if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k)] &&
          prev_map.find(coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)] &&
          prev_map.find(coordinate_dim3(pos_m, pos_n + square_size_j, pos_k + square_size_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k + square_size_k)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n, pos_k + square_size_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k + square_size_k)] &&
          prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k + square_size_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k + square_size_k)]) {
        next_map[coordinate_dim3(pos_m, pos_n, pos_k)] = true;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k + square_size_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k + square_size_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k + square_size_k)] = false;
      }
    }
    //以下涵盖了一个大一倍方块的数量大于（merge_to_2x2x2_threshold=6）的结果，但要求新的2x2x2的大方块的左上角必须有小方块
    const int merge_to_2x2x2_threshold = 6;
    for (auto &x : prev_map) {
      if (!x.second) continue;
      pos_m = x.first.pos_i;
      pos_n = x.first.pos_j;
      pos_k = x.first.pos_k;
      int num_of_small_metaops = 1;
      if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size_j, pos_k + square_size_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k + square_size_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n, pos_k + square_size_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k + square_size_k)])
          num_of_small_metaops++;
        else
          continue;
      }
      if (prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k + square_size_k)) != prev_map.end()) {
        if (prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k + square_size_k)])
          num_of_small_metaops++;
        else
          continue;
      }

      if (num_of_small_metaops >= merge_to_2x2x2_threshold) {
        next_map[coordinate_dim3(pos_m, pos_n, pos_k)] = true;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k + square_size_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k + square_size_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n + square_size_j, pos_k + square_size_k)] = false;
      }
    }

    for (auto &x : prev_map) {
      if (!x.second) continue;
      pos_m = x.first.pos_i;
      pos_n = x.first.pos_j;
      pos_k = x.first.pos_k;
      if (prev_map.find(coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)) != prev_map.end() &&
          prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)]) {
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k + square_size_k)] = false;
        next_map_1x1x2[coordinate_dim3(pos_m, pos_n, pos_k)] = true;
      } else if (prev_map.find(coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)) != prev_map.end() &&
                 prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)]) {
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m + square_size_i, pos_n, pos_k)] = false;
        next_map_2x1x1[coordinate_dim3(pos_m, pos_n, pos_k)] = true;
      } else if (prev_map.find(coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)) != prev_map.end() &&
                 prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)]) {
        prev_map[coordinate_dim3(pos_m, pos_n, pos_k)] = false;
        prev_map[coordinate_dim3(pos_m, pos_n + square_size_j, pos_k)] = false;
        next_map_1x2x1[coordinate_dim3(pos_m, pos_n, pos_k)] = true;
      }
    }

    // 将这一轮的 meta-op 放入结果对应的 list 里
    std::vector<Cube> cubes_list;
    for (auto &x : prev_map) {
      if (x.second) {
        cubes_list.push_back(Generater_A_Cube_from_3dim_space(x.first.pos_i, x.first.pos_j, x.first.pos_k,
                                                              square_size_i, square_size_j, square_size_k));
      }
    }
    if (cubes_list.size() != 0) cubes_list_list_.push_back(cubes_list);

    // prepare for the next iteration
    if (next_map_1x1x2.size() != 0) {
      stk.push(next_map_1x1x2);
      stk_square_size.push(coordinate_dim3(square_size_i, square_size_j, square_size_k * 2));
    }
    if (next_map_2x1x1.size() != 0) {
      stk.push(next_map_2x1x1);
      stk_square_size.push(coordinate_dim3(square_size_i * 2, square_size_j, square_size_k));
    }
    if (next_map_1x2x1.size() != 0) {
      stk.push(next_map_1x2x1);
      stk_square_size.push(coordinate_dim3(square_size_i, square_size_j * 2, square_size_k));
    }

    if (next_map.size() != 0) {
      stk.push(next_map);
      stk_square_size.push(coordinate_dim3(square_size_i*2, square_size_j*2, square_size_k*2));
    }

    next_map_2x1x1.clear();
    next_map_1x2x1.clear();
    next_map_1x1x2.clear();
    next_map.clear();
    prev_map.clear();
  }

}

  void Square_Spliter::fusion_by_kernel_num_lower_imit(size_t min_num_of_cluster){
    // max_num_of_reduce=-1 means there is no reduce-sum relation, apply in output-sparsity
    fusion_by_kernel_num_lower_imit(min_num_of_cluster, -1);
  }


  void Square_Spliter::fusion_by_kernel_num_lower_imit(size_t min_num_of_cluster, int max_num_of_reduce=-1){
    /*
    max_num_of_reduce=-1 : means there exist no reduce relation;
    max_num_of_reduce=0 : means choose num_of_relation automically;
    max_num_of_reduce>0 : means choose num_of_relation as max_num_of_reduce
    */
    std::vector<std::vector<Cube>> temp_list_list;
    std::vector<Cube> temp_list;
    int cur_num_reduce=0;
    size_t num = 0;
    bool is_automically_reduce=false;
    // we set max_num_of_reduce equals to cubes_list_list_.size()+1;
    // to make sure enough reduce kernel, there will be no within-kernel reducation.
    if(max_num_of_reduce==-1){
      max_num_of_reduce = cubes_list_list_.size()+1;
    }
    else if(max_num_of_reduce==0){
      max_num_of_reduce = 1;
      is_automically_reduce = true;
    }

    for (auto &cubes_list : cubes_list_list_) {
      if (cubes_list.size() >= min_num_of_cluster) {
        temp_list_list.push_back(cubes_list);
      } else {
        num += cubes_list.size();
        cur_num_reduce ++;
        temp_list.insert(temp_list.end(), cubes_list.begin(), cubes_list.end());
        // （1）当前kernel的meta-op的数量已经达到最低限制，或者
        // （2）当前kernel内的reduce-sum关系已经达到最大限制，则将这部分meta-op组成一个最终的kernel
        if (num > min_num_of_cluster || cur_num_reduce==max_num_of_reduce) {
          temp_list_list.push_back(temp_list);
          temp_list.clear();
          num = 0;
          cur_num_reduce=0;
        }
      }
    }
    if (temp_list.size() != 0) temp_list_list.push_back(temp_list);
    swap(temp_list_list, cubes_list_list_);  

    // If is_automically_reduce is on， 我们会自动消除那些小cubes_list（size<3）
    // 消除的方法是将其中的meta-op放入到其他kernel中，在不产生新的reduce-sum 的条件下
    if(is_automically_reduce){
      int num_of_small_kernel=0;
      for (auto &cubes_list : cubes_list_list_) {
        if(cubes_list.size()<=3){
          num_of_small_kernel++;
        }
      }
      if(num_of_small_kernel<=1){
        return;
      }
      else{
        fusion_by_kernel_num_lower_imit(min_num_of_cluster, 2);
      }
    }


    // 确定kernel内meta-op数量的均值的最小限制
    size_t avg_num;
    size_t min_avg_num;
    if(K_*K_/M_/N_ <=4){
      min_avg_num=5;
    }
    else if(K_*K_/M_/N_<=8){
      min_avg_num=10;
    }
    else{
      min_avg_num=15;
    }

    // 如果meta-op的均值小于最小限制，则将两个kernel融合成一个，即使会引入新的reduce关系
    while(true){
      avg_num=0;
      for(auto & cubes_list : cubes_list_list_){
        avg_num += cubes_list.size();
      }
      avg_num /= cubes_list_list_.size(); 
      if( avg_num < min_avg_num && cubes_list_list_.size()>1){
        fusion_by_kernel_num_lower_imit(min_num_of_cluster, 2);
      }
      else{
        break;
      }
    }

  }

  bool Square_Spliter::No_Reduce_Overlap(Cube & meta_op, std::vector<Cube> &cubes_list, int sparse_type){
    int64_t lower_pos, upper_pos;
    if(sparse_type==1){
      lower_pos = meta_op.get_top();
      upper_pos = meta_op.get_bottom();
    }
    else if(sparse_type==2){
      lower_pos = meta_op.get_left();
      upper_pos = meta_op.get_right();
    }
    else{
      std::cout << "Error Sparse Type in No_Reduce_Overlap" << std::endl;
      exit(-1);
    }

    if(cubes_list.empty()){
      return false;
    }
    int64_t another_lower_pos=0, another_upper_pos=0;
    for(auto & cube : cubes_list){
      if(sparse_type==1){
        another_lower_pos = cube.get_top();
        another_upper_pos = cube.get_bottom();
      }
      else if(sparse_type==2){
        another_lower_pos = cube.get_left();
        another_upper_pos = cube.get_right();
      }
      if( !(lower_pos>=another_upper_pos || upper_pos<=another_lower_pos) ){
        return false;
      }
    }  
    return true;
  }


  void Square_Spliter::split_by_kernel_num_upper_limit(size_t num_of_cluster, int sparse_type){
    split_by_kernel_num_upper_limit(num_of_cluster);
    if(sparse_type==3)
      return;

    for (auto &cubes_list : cubes_list_list_) {
      if(cubes_list.size()<2){
        // 对于每一个meta-op
        for(auto it = cubes_list.begin(); it != cubes_list.end(); it++){
          //对于每一个list，看能不能融合进去
          // for(auto &cubes_list2 : (cubes_list_list_)){
          for(auto it_2 = cubes_list_list_.rbegin(); it_2 != cubes_list_list_.rend(); it_2++){
            auto & cubes_list2 = *(it_2);  
            if( No_Reduce_Overlap(*it, cubes_list2, sparse_type)){
              cubes_list2.push_back(*it);
              cubes_list.erase(it--);
              break;
            }
          }
        }
      }
    }

    for(auto it = cubes_list_list_.begin(); it != cubes_list_list_.end(); it++){
      if(it->empty()){
        cubes_list_list_.erase(it--);
      }
    }

  }

void Square_Spliter::split_by_kernel_num_upper_limit(size_t num_of_cluster) {
  std::vector<std::vector<Cube>> temp_list_list;
  for (auto &cubes_list : cubes_list_list_) {
    size_t num = 0;
    // 如果当前cubes_list.size() 超过num_of_cluster的两倍，则将其分成 num_of_cluster 大小的多个列表
    while (num + num_of_cluster * 2 < cubes_list.size()) {
      std::vector<Cube> temp(cubes_list.begin() + num, cubes_list.begin() + num + num_of_cluster);
      temp_list_list.push_back(temp);
      num += num_of_cluster;
    }
    std::vector<Cube> temp(cubes_list.begin() + num, cubes_list.end());
    temp_list_list.push_back(temp);
  }

  swap(temp_list_list, cubes_list_list_);
}

void Square_Spliter::flatten_meta_list_list() {
  std::vector<std::vector<Cube>> temp_list_list;
  for (auto &cubes_list : cubes_list_list_) {
    for (auto &cube : cubes_list) temp_list_list.push_back({cube});
  }

  swap(temp_list_list, cubes_list_list_);
}

void Square_Spliter::Split_By_Reduce_Relation(int sparse_type) {
  std::vector<std::list<Cube>> final_cube_list;

  for (auto &cubes_list : cubes_list_list_){
    if(cubes_list.empty()){
      std::cout << "Error! There is empty cubes_list;" << std::endl;
      exit(-1);
    }

    int64_t length, granularity, lower_pos, upper_pos;
    switch(sparse_type){
      case 1:
        length= M_;
        granularity = granularity_[0];
        break;
      case 2:
        length= N_;
        granularity = granularity_[1];
        break;
      default:
        std::cout << "Error Sparse Type in Split_By_Reduce_Relation" << std::endl;
        exit(-1);
    }

    // 根据 granularity 得到间隔数目
    int num_interval = length/granularity;
    std::vector<int> bucket_statistic(num_interval, 0);
    // 遍历每一个间隔，统计其穿过的meta-op的数量
    for(auto & meta_op: cubes_list){
      if(sparse_type==1){
        lower_pos = meta_op.get_top();
        upper_pos = meta_op.get_bottom();
      }
      else{
        lower_pos = meta_op.get_left();
        upper_pos = meta_op.get_right();
      }
      for(int i=lower_pos/granularity; i<upper_pos/granularity;i++)
        bucket_statistic[i]++;
    } 
    // 某条间隔穿过的meta-op的数量，决定了整个meta-op set中的reduce-sum关系的最大值
    // 这个最大值也是我们分成没有reduce-sum关系所需要的最小kernel的数量
    int max_bucket_num = *max_element(bucket_statistic.begin(),bucket_statistic.end()); 
    std::vector<std::list<Cube>> cur_cubes_list_list(max_bucket_num);
    int pos=-1;
    bool is_put;
    std::vector<std::vector<bool>> put_flag(max_bucket_num, std::vector<bool>(num_interval, false));

    for(auto & meta_op: cubes_list){
      // 为每一个meta-op寻找其合适的kernel，确保kernel内的meta-op间不出现reduce-sum关系
      while(true){
        pos = (pos+1)%max_bucket_num;
        is_put=false;
        if(sparse_type==1){
          lower_pos = meta_op.get_top();
          upper_pos = meta_op.get_bottom();
        }
        else{
          lower_pos = meta_op.get_left();
          upper_pos = meta_op.get_right();
        }
        // 查看这个meta-op所横跨的范围内，当前kernel有没有其余的meta-op也在这个范围内出现
        for (int i=lower_pos/granularity; i<upper_pos/granularity;i++){
          if(put_flag[pos][i]){
            is_put=true;
            break;
          }
        }
        if(is_put)
          continue;
        // 此时确保这个meta-op所横跨的范围内，当前kernel没有其余任何meta-op，
        // 将当前meta-op放到此kernel，并标记此kernel的这些范围已有meta-op占据 
        for (int i=lower_pos/granularity; i<upper_pos/granularity;i++){
          put_flag[pos][i] = true;
        }
        cur_cubes_list_list[pos].push_back(meta_op);
        break;
      }
    }

    // 根据reduce-sum关系，得到一个meta-op set的最终所对应的kernel的meta-op分配结果
    for(auto &cubes_list : cur_cubes_list_list){
      if(!cubes_list.empty()){
        final_cube_list.push_back(cubes_list);
      }
    }
  }

  cubes_list_list_.clear();
  cubes_list_list_.resize(final_cube_list.size());
  int ii = 0;
  for (auto &cubes_list : final_cube_list) {
    cubes_list_list_[ii++].assign(cubes_list.begin(), cubes_list.end());
  }
}

Cube Square_Spliter::Generater_A_Cube_from_data_space(coordinate_dim2 position, int64_t square_size_1,
                                                      int64_t square_size_2, int sparse_type) {
  int64_t pos_1 = position.pos_m;
  int64_t pos_2 = position.pos_n;
  switch (sparse_type) {
    case 1:
      return Generater_A_Cube_from_X1_input_space(pos_1, pos_2, square_size_1, square_size_2);
    case 2:
      return Generater_A_Cube_from_X2_input_space(pos_1, pos_2, square_size_1, square_size_2);
    case 3:
      return Generater_A_Cube_from_output_space(pos_1, pos_2, square_size_1, square_size_2);
    default:
      std::cout << "Fault when generate Cube" << std::endl;
      exit(-1);
      return Generater_A_Cube_from_output_space(pos_1, pos_2, square_size_1, square_size_2);
  }
  // for compilation-correct;
  return Generater_A_Cube_from_output_space(pos_1, pos_2, square_size_1, square_size_2);
}

Cube Square_Spliter::Generater_A_Cube_from_X1_input_space(int64_t pos_m, int64_t pos_k, int64_t square_size_row,
                                                          int64_t square_size_k) {
  int64_t top = pos_m * granularity_[0];
  int64_t bottom = (pos_m + square_size_row) * granularity_[0];
  int64_t left = 0;
  int64_t right = N_;
  int64_t front = pos_k * granularity_[2];
  int64_t back = (pos_k + square_size_k) * granularity_[2];

  return Cube(left, right, top, bottom, front, back);
}

Cube Square_Spliter::Generater_A_Cube_from_X2_input_space(int64_t pos_n, int64_t pos_k, int64_t square_size_line,
                                                          int64_t square_size_k) {
  int64_t top = 0;
  int64_t bottom = M_;
  int64_t left = pos_n * granularity_[1];
  int64_t right = (pos_n + square_size_line) * granularity_[1];
  int64_t front = pos_k * granularity_[2];
  int64_t back = (pos_k + square_size_k) * granularity_[2];

  return Cube(left, right, top, bottom, front, back);
}

Cube Square_Spliter::Generater_A_Cube_from_output_space(int64_t pos_m, int64_t pos_n, int64_t square_size_row,
                                                        int64_t square_size_line) {
  int64_t top = pos_m * granularity_[0];
  int64_t bottom = (pos_m + square_size_row) * granularity_[0];
  int64_t left = pos_n * granularity_[1];
  int64_t right = (pos_n + square_size_line) * granularity_[1];
  int64_t front = 0;
  int64_t back = K_;

  return Cube(left, right, top, bottom, front, back);
}

Cube Square_Spliter::Generater_A_Cube_from_3dim_space(int64_t pos_m, int64_t pos_n, int64_t pos_k,
                                                      int64_t square_size_m, int64_t square_size_n,
                                                      int64_t square_size_k) {
  int64_t top = pos_m * granularity_[0];
  int64_t bottom = (pos_m + square_size_m) * granularity_[0];
  int64_t left = pos_n * granularity_[1];
  int64_t right = (pos_n + square_size_n) * granularity_[1];
  int64_t front = pos_k * granularity_[2];
  int64_t back = (pos_k + square_size_k) * granularity_[2];

  return Cube(left, right, top, bottom, front, back);
}

bool Replacer::InlineInnerFuncGraph(const FuncGraphPtr &fg) {
  auto mng = fg->manager();
  MS_EXCEPTION_IF_NULL(mng);
  bool changed = false;
  auto cnodes = fg->GetOrderedCnodes();
  for (const auto &n : cnodes) {
    auto graph_kernel_g = GetCNodeFuncGraph(n);
    if (graph_kernel_g == nullptr) {
      continue;
    }
    AnfNodePtrList inp(n->inputs().begin() + 1, n->inputs().end());
    auto out = InlineClone(graph_kernel_g, fg, inp, n->input(0)->scope());
    (void)mng->Replace(n, out);
    changed = true;
  }
  return changed;
}

void Replacer::SetCNodeKernelInfo(const CNodePtr &node) {
  auto kernel_info = std::make_shared<device::KernelInfo>();
  kernel_info->set_select_kernel_build_info(GenerateKernelBuildInfo(node));
  node->set_kernel_info(kernel_info);
}

void Replacer::SetValueNodeKernelInfo(const ValueNodePtr &node, const TypeId &type){
  auto kernel_info = std::make_shared<device::KernelInfo>();
  node->set_kernel_info(kernel_info);
  auto kernel_build_info_builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  kernel_build_info_builder->SetOutputsFormat({kOpFormat_DEFAULT});
  kernel_build_info_builder->SetOutputsDeviceType({type});
  AnfAlgo::SetSelectKernelBuildInfo(kernel_build_info_builder->Build(), node.get());
}

std::shared_ptr<kernel::KernelBuildInfo> Replacer::GenerateKernelBuildInfo(const CNodePtr &node) {
  std::vector<std::string> inputs_format;
  std::vector<std::string> outputs_format;
  std::vector<TypeId> inputs_type;
  std::vector<TypeId> outputs_type;
  kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
  // std::cout << "Start GenerateKernelBuildInfo for " << node->fullname_with_scope() << std::endl;
  int64_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  for (int64_t input_index = 0; input_index < input_num; ++input_index) {
    inputs_type.push_back(common::AnfAlgo::GetPrevNodeOutputInferDataType(node, input_index));
    inputs_format.push_back(kOpFormat_DEFAULT);
  }
  int64_t output_num = common::AnfAlgo::GetAllOutput(node).size();

  for (int64_t output_index = 0; output_index < output_num; ++output_index) {
    outputs_type.push_back(common::AnfAlgo::GetOutputInferDataType(node, output_index));
    outputs_format.push_back(kOpFormat_DEFAULT);
  }
  builder.SetInputsDeviceType(inputs_type);
  builder.SetInputsFormat(inputs_format);
  builder.SetOutputsDeviceType(outputs_type);
  builder.SetOutputsFormat(outputs_format);
  builder.SetKernelType(KernelType::AKG_KERNEL);

  // std::cout << "GenerateKernelBuildInfo for " << node->fullname_with_scope() << std::endl;
  MS_LOG_DEBUG << "GenerateKernelBuildInfo for " << node->fullname_with_scope();
  return builder.Build();
}

CNodePtr Replacer::AddCNodeByFuncGraph(const FuncGraphPtr &main_graph, const FuncGraphPtr &sub_graph, const std::vector<AnfNodePtr> &all_input_nodes){
  std::vector<AnfNodePtr> fn_inputs = {NewValueNode(sub_graph)};
  (void)fn_inputs.insert(fn_inputs.end(), all_input_nodes.cbegin(), all_input_nodes.cend());
  auto fuse_cnode = main_graph->NewCNode(fn_inputs);
  fuse_cnode->set_abstract(sub_graph->output()->abstract());
  Callback::Instance()->SetGraphKernelNodeKernelInfo(fuse_cnode);
  return fuse_cnode;
}

CNodePtr Replacer::AddCNode(const FuncGraphPtr &graph, const ValueNodePtr &function, const std::vector<AnfNodePtr> &inputs, const abstract::AbstractBasePtr &abstract, const std::unordered_map<std::string, ValuePtr> &attrs){
  std::vector<AnfNodePtr> all_inputs = {function};
  all_inputs.insert(all_inputs.end(), inputs.begin(), inputs.end());
  auto node = graph->NewCNode(all_inputs);
  for(const auto &[key, value]: attrs){
    common::AnfAlgo::SetNodeAttr(key, value, node);
  }
  node->set_abstract(abstract);
  SetCNodeKernelInfo(node);
  return node;
}

CNodePtr Replacer::AddLoadNode(const FuncGraphPtr &graph, const AnfNodePtr &x1_node,
                                             const AnfNodePtr &x2_node) {
  return AddCNode(
    graph,
    NewValueNode(prim::kPrimLoad),
    {x1_node, x2_node},
    x1_node->abstract()
  );
}


void Replacer::ProcessOriginCNodeUser(const FuncGraphPtr &graph, const AnfNodePtr &new_output_node, const AnfNodePtr &origin_node) {
  auto mng = graph->manager();
  auto users = mng->node_users()[origin_node];
  for (const auto &[user_node, index] : users) {
    user_node->cast<CNodePtr>()->set_input(index, new_output_node);
  }
}

AnfNodePtr Replacer::AddMonadNode() {
  auto u = NewValueNode(kUMonad);
  u->set_abstract(kUMonad->ToAbstract());
  SetValueNodeKernelInfo(u, type_);
  return u;
}

CNodePtr Replacer::AddUpdateState(const FuncGraphPtr &graph, const AnfNodePtr &node1,
                                               const AnfNodePtr &node2) {
  return AddCNode(
    graph,
    NewValueNode(prim::kPrimUpdateState),
    {node1, node2},
    node2->abstract()
  );
}

ValueNodePtr Replacer::AddZeroNode(const std::vector<int64_t> &shape) {
  // size_t size = graph_number_ * shape_[0] * shape_[1] * shape_[2];
  size_t size = 1;
  for(const auto& x: shape) size *= x;
  tensor::TensorPtr t;
  if (type_ == kNumberTypeFloat64) {
    std::vector<double> zeor_data(size, 0);
    t = std::make_shared<tensor::Tensor>(
      tensor::Tensor(type_, shape, zeor_data.data(), sizeof(double) * size));
  } else if (type_ == kNumberTypeFloat32) {
    std::vector<float> zeor_data(size, 0);
    t = std::make_shared<tensor::Tensor>(
      tensor::Tensor(type_, shape, zeor_data.data(), sizeof(float) * size));
  } else if (type_ == kNumberTypeFloat16) {
    std::vector<float16> zeor_data(size, static_cast<float16>(0));
    t = std::make_shared<tensor::Tensor>(tensor::Tensor(type_, shape,
                                                        zeor_data.data(), sizeof(float16) * size));
  } else if (type_ == kNumberTypeInt32) {
    std::vector<int32_t> zeor_data(size, 0);
    t = std::make_shared<tensor::Tensor>(tensor::Tensor(type_, shape,
                                                        zeor_data.data(), sizeof(int32_t) * size));
  } else if (type_ == kNumberTypeInt64) {
    std::vector<int64_t> zeor_data(size, 0);
    t = std::make_shared<tensor::Tensor>(tensor::Tensor(type_, shape,
                                                        zeor_data.data(), sizeof(int64_t) * size));
  } else {
    std::cout << "unsupport dtype for zero node : " << type_ << std::endl;
    exit(-1);
  }
  auto zero_value_node = NewValueNode(t);
  zero_value_node->set_abstract(t->ToAbstract());
  SetValueNodeKernelInfo(zero_value_node, type_);

  return zero_value_node;
}

ValueNodePtr Replacer::AddIndexValue(std::vector<uint16_t> &index_value){
  tensor::TensorPtr index_tensor = std::make_shared<tensor::Tensor>(tensor::Tensor(kNumberTypeUInt16, {int64_t(index_value.size())},
                                                        index_value.data(), sizeof(uint16_t) * index_value.size()));
  auto index_value_node = NewValueNode(index_tensor);
  index_value_node->set_abstract(index_tensor->ToAbstract());
  SetValueNodeKernelInfo(index_value_node, kNumberTypeUInt16);
  return index_value_node;
}


FuncGraphPtr SparseBatchMatMulReplacer::CreateReduceSumSubgraph(){
  FuncGraphPtr new_graph = std::make_shared<FuncGraph>();
  ParameterPtr x1_para = new_graph->add_parameter();

  x1_para->set_abstract(std::make_shared<abstract::AbstractTensor>(
    TypeIdToType(type_),
    std::make_shared<abstract::Shape>(std::vector<int64_t>{int64_t(split_result_.num_output_), B_, M_, N_})));

  auto reduce_sum = AddReduceSum(new_graph, x1_para, {B_, M_, N_}, false, 0);
  new_graph->set_output(reduce_sum);

  FuncGraphManagerPtr mng = GkUtils::GetFuncGraphManager(new_graph);
  MS_EXCEPTION_IF_NULL(mng);
  (void)InlineInnerFuncGraph(new_graph);

  return new_graph;
}

CNodePtr Replacer::AddInplaceAssignEx(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &all_input_nodes) {
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("InplaceAssignEx")),
    all_input_nodes,
    all_input_nodes[0]->abstract(),
    {{"fake_output", MakeValue(true)}}
  );
}

CNodePtr Replacer::AddSlice(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &offsets, const std::vector<int64_t> &sizes){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(sizes));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>(kSliceOpName)),
    {input_node},
    abstract,
    {
      {kAttrBegin, MakeValue(offsets)},
      {kAttrSize, MakeValue(sizes)}
    }
  );
}

CNodePtr Replacer::AddBatchMatMul(const FuncGraphPtr &graph, const CNodePtr &input_x1, const CNodePtr &input_x2, const std::vector<int64_t> &output_shape, bool transpose_x1, bool transpose_x2){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  ValuePtr dtype;
  // TODO: modify dst_type!!
  if (type_ == kNumberTypeFloat16) {
    dtype = MakeValue("float16");
  } else if (type_ == kNumberTypeFloat32) {
    dtype = MakeValue("float32");
  } else if (type_ == kNumberTypeFloat32) {
    dtype =  MakeValue("float64");
  } else if (type_ == kNumberTypeInt32) {
    dtype =  MakeValue("int32");
  } else if (type_ == kNumberTypeInt64) {
    dtype =  MakeValue("int64");
  }else {
    std::cout << "TODO: data type need to support!" << std::endl;
    exit(-1);
  }

  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>(kBatchMatMulOpName)),
    {input_x1, input_x2},
    abstract,
    {
      {"dst_type", dtype},
      {"transpose_x1", MakeValue(transpose_x1)},
      {"transpose_x2", MakeValue(transpose_x2)},
      {"transpose_a", MakeValue(transpose_x1)},
      {"transpose_b", MakeValue(transpose_x2)}
    }
  );                          
}

CNodePtr Replacer::AddMatMul(const FuncGraphPtr &graph, const CNodePtr &input_x1, const CNodePtr &input_x2, const std::vector<int64_t> &output_shape, bool transpose_x1, bool transpose_x2){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  ValuePtr dtype;
  // TODO: modify dst_type!!
  if (type_ == kNumberTypeFloat16) {
    dtype = MakeValue("float16");
  } else if (type_ == kNumberTypeFloat32) {
    dtype = MakeValue("float32");
  } else if (type_ == kNumberTypeFloat32) {
    dtype =  MakeValue("float64");
  } else if (type_ == kNumberTypeInt32) {
    dtype =  MakeValue("int32");
  } else if (type_ == kNumberTypeInt64) {
    dtype =  MakeValue("int64");
  }else {
    std::cout << "TODO: data type need to support!" << std::endl;
    exit(-1);
  }

  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>(kMatMulOpName)),
    {input_x1, input_x2},
    abstract,
    {
      {"dst_type", dtype},
      {"transpose_x1", MakeValue(transpose_x1)},
      {"transpose_x2", MakeValue(transpose_x2)},
      {"transpose_a", MakeValue(transpose_x1)},
      {"transpose_b", MakeValue(transpose_x2)}
    }
  );                          
}

CNodePtr Replacer::AddInverseSlice(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, const std::vector<int64_t> &offsets, const std::vector<int64_t> &sizes, int mode){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("InverseSlice")),
    {input_node},
    abstract,
    {
      {"offset", MakeValue(offsets)},
      {"size", MakeValue(sizes)},
      {"mode", MakeValue(mode)}
    }
  );
}

CNodePtr Replacer::AddReshape(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("Reshape")),
    {input_node},
    abstract
  );
}

CNodePtr Replacer::AddTranspose(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, const std::vector<int64_t> &perm){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("Reshape")),
    {input_node},
    abstract,
    {{"perm", MakeValue(perm)}}
  );
}

CNodePtr Replacer::AddIm2Col(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, const std::vector<int64_t> &pads, const std::vector<int64_t> &strides){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("Im2Col")),
    {input_node},
    abstract,
    {
      {"pads", MakeValue(pads)},
      {"strides", MakeValue(strides)}
    }
  );
}

CNodePtr Replacer::AddBroadcastTo(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("BroadcastTo")),
    {input_node},
    abstract
  );
}

CNodePtr Replacer::AddReorder(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const AnfNodePtr &index_node, int axis, int granularity){
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("Reorder")),
    {input_node, index_node},
    input_node->abstract(),
    {
      {"axis", MakeValue(axis)},
      {"granularity", MakeValue(int64_t(granularity))},
      {"index_inputs", MakeValue(std::vector<int64_t>({1}))}
    }
  );
}

CNodePtr Replacer::AddPad(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &padding_sizes, const std::vector<int64_t> &output_shape){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>("Pad")),
    {input_node},
    abstract,
    {
      {"padding_sizes", MakeValue(padding_sizes)}
    }
  );
}

CNodePtr Replacer::AddReduceSum(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const std::vector<int64_t> &output_shape, bool keep_dims, int axis){
  auto abstract =
    std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_), std::make_shared<abstract::Shape>(output_shape));
  return AddCNode(
    graph,
    NewValueNode(std::make_shared<Primitive>(kReduceSumOpName)),
    {input_node},
    abstract,
    {
      {"keep_dims", MakeValue(keep_dims)},
      {"axis", MakeValue(axis)}
    }
  );
}

SparseBatchMatMulReplacer::SparseBatchMatMulReplacer(const FuncGraphPtr &graph, const AnfNodePtr &node, const SplitResult &split_result)
  : Replacer(graph, node, split_result){
  x1_node_ = common::AnfAlgo::GetInputNode(node->cast<CNodePtr>(), 0);
  x2_node_ = common::AnfAlgo::GetInputNode(node->cast<CNodePtr>(), 1);
  transpose_x1_ = common::AnfAlgo::GetNodeAttr<bool>(node, "transpose_x1");
  transpose_x2_ = common::AnfAlgo::GetNodeAttr<bool>(node, "transpose_x2");
  auto shape = GetBatchMatMulShape(node);
  B_ = shape[0];
  M_ = shape[1];
  N_ = shape[2];
  K_ = shape[3];
  is_ascend_ = false;
}

void SparseBatchMatMulReplacer::Replace(){
  // std::vector<std::vector<int>> to_nth_output_list;
  // std::vector<std::vector<int>> mode_list;
  // num_output_ = AssignMetaOps(split_result.meta_ops_list_list_, to_nth_output_list, mode_list);

  std::vector<FuncGraphPtr> subgraphs;
  for (size_t i = 0; i < split_result_.meta_ops_list_list_.size(); ++i) {
    auto new_subgraph = CreateSubgraph(i);
    new_subgraph->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue("SparseBatchMatMul_Kernel" + std::to_string(i)));
    new_subgraph->set_attr("layout_transform", MakeValue("on"));
    subgraphs.push_back(new_subgraph);
  }
  ValueNodePtr zero_node;
  if(split_result_.num_output_ == 1){
    zero_node = AddZeroNode({B_, M_, N_});
  }else{
    zero_node = AddZeroNode({int64_t(split_result_.num_output_), B_, M_, N_});
  }
  
  CNodePtr fused_node, update_state_node, load_node;
  for (size_t i = 0; i < subgraphs.size(); ++i) {
    if (i == 0) {
      fused_node = AddCNodeByFuncGraph(graph_, subgraphs[0], {x1_node_, x2_node_, zero_node});
      auto monad_node = AddMonadNode();
      update_state_node = AddUpdateState(graph_, monad_node, fused_node);
    } else {
      fused_node = AddCNodeByFuncGraph(graph_, subgraphs[i], {x1_node_, x2_node_, load_node});
      update_state_node = AddUpdateState(graph_, update_state_node, fused_node);
    }
    load_node = AddLoadNode(graph_, zero_node, update_state_node);
  }

  if(split_result_.num_output_ == 1){
    ProcessOriginCNodeUser(graph_, load_node, origin_node_);
  }else{
    auto reduce_sum_subgraph = CreateReduceSumSubgraph();
    reduce_sum_subgraph->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue("ReduceSum_Kernel"));
    auto reduce_sum = AddCNodeByFuncGraph(graph_, reduce_sum_subgraph, {load_node});
    ProcessOriginCNodeUser(graph_, reduce_sum, origin_node_);
  }

  graphkernel::GkUtils::UpdateFuncGraphManager(graph_->manager(), graph_);
}

FuncGraphPtr SparseBatchMatMulReplacer::CreateSubgraph(size_t nth_graph){
  if(is_ascend_){
    return CreateSubgraphAscend(nth_graph);
  }else{
    return CreateSubgraphGpu(nth_graph);
  }
}

FuncGraphPtr SparseBatchMatMulReplacer::CreateSubgraphAscend(size_t nth_graph){
  FuncGraphPtr new_graph = std::make_shared<FuncGraph>();
  ParameterPtr x1_para = new_graph->add_parameter();
  // x1_para->set_abstract(x1_node_->abstract());
  x1_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{B_, K_/16, M_/16, 16, 16})));
  ParameterPtr x2_para = new_graph->add_parameter();
  // x2_para->set_abstract(x2_node_->abstract());
    x2_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{B_, K_/16, N_/16, 16, 16})));
  ParameterPtr x3_para = new_graph->add_parameter();
  if(split_result_.num_output_ == 1){
    // x3_para->set_abstract(origin_node_->abstract());
    x3_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{B_, N_/16, M_/16, 16, 16})));
  }else{
    x3_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{int64_t(split_result_.num_output_), B_, N_/16, M_/16, 16, 16})));
  }

  std::vector<AnfNodePtr> nodes_for_inplace = {x3_para};
  for(size_t i=0; i<split_result_.meta_ops_list_list_[nth_graph].size(); ++i){
    std::vector<int64_t> slice_offsets_x1, slice_sizes_x1, slice_offsets_x2, slice_sizes_x2, output_offsets, output_sizes;
    if(!transpose_x1_){
      slice_offsets_x1 = {0, split_result_.meta_ops_list_list_[nth_graph][i][4]/16, split_result_.meta_ops_list_list_[nth_graph][i][0]/16, 0, 0};
      slice_sizes_x1 = {B_, (split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4])/16, (split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0])/16, 16, 16};
    } else{
      slice_offsets_x1 = {0, split_result_.meta_ops_list_list_[nth_graph][i][0]/16, split_result_.meta_ops_list_list_[nth_graph][i][4]/16, 0, 0};
      slice_sizes_x1 = {B_, (split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0])/16, (split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4])/16, 16, 16};
    }
    if(!transpose_x2_){
      slice_offsets_x2 = {0, split_result_.meta_ops_list_list_[nth_graph][i][2]/16, split_result_.meta_ops_list_list_[nth_graph][i][4]/16, 0, 0};
      slice_sizes_x2 = {B_, (split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2])/16, (split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4])/16, 16, 16};
    }else{
      slice_offsets_x2 = {0, split_result_.meta_ops_list_list_[nth_graph][i][4]/16, split_result_.meta_ops_list_list_[nth_graph][i][2]/16, 0, 0};
      slice_sizes_x2 = {B_, (split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4])/16, (split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2])/16, 16, 16};
    }
    output_offsets = {0, split_result_.meta_ops_list_list_[nth_graph][i][2]/16, split_result_.meta_ops_list_list_[nth_graph][i][0]/16,  0, 0};
    output_sizes = {B_, (split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2])/16,(split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0])/16,  16, 16};

    auto sliced_x1 = AddSlice(new_graph, x1_para, slice_offsets_x1, slice_sizes_x1);
    auto sliced_x2 = AddSlice(new_graph, x2_para, slice_offsets_x2, slice_sizes_x2);
    auto batch_matmul = AddBatchMatMul(new_graph, sliced_x1, sliced_x2, output_sizes, transpose_x1_, transpose_x2_);

    CNodePtr inverse_slice;
    if(split_result_.num_output_ == 1){
      inverse_slice = AddInverseSlice(new_graph, batch_matmul, {B_,  N_/16,M_/16, 16, 16}, output_offsets, output_sizes, split_result_.mode_list_[nth_graph][i]);
    }else{
      output_offsets.insert(output_offsets.begin(), split_result_.to_nth_output_list_[nth_graph][i]);
      output_sizes.insert(output_sizes.begin(), 1);
      auto reshape = AddReshape(new_graph, batch_matmul, output_sizes);
      inverse_slice = AddInverseSlice(new_graph, reshape, {int64_t(split_result_.num_output_), B_, N_/16,M_/16, 16, 16}, output_offsets, output_sizes, split_result_.mode_list_[nth_graph][i]);
    }
    nodes_for_inplace.push_back(inverse_slice);
  }

  auto inplace_assign = AddInplaceAssignEx(new_graph, nodes_for_inplace);

  new_graph->set_output(inplace_assign);

  FuncGraphManagerPtr mng = GkUtils::GetFuncGraphManager(new_graph);
  MS_EXCEPTION_IF_NULL(mng);
  (void)InlineInnerFuncGraph(new_graph);

  return new_graph;
}

FuncGraphPtr SparseBatchMatMulReplacer::CreateSubgraphGpu(size_t nth_graph){
  FuncGraphPtr new_graph = std::make_shared<FuncGraph>();
  ParameterPtr x1_para = new_graph->add_parameter();
  x1_para->set_abstract(x1_node_->abstract());

  ParameterPtr x2_para = new_graph->add_parameter();
  x2_para->set_abstract(x2_node_->abstract());

  ParameterPtr x3_para = new_graph->add_parameter();
  if(split_result_.num_output_ == 1){
    x3_para->set_abstract(origin_node_->abstract());
  }else{
    x3_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{int64_t(split_result_.num_output_), B_, M_, N_})));
  }

  std::vector<AnfNodePtr> nodes_for_inplace = {x3_para};
  for(size_t i=0; i<split_result_.meta_ops_list_list_[nth_graph].size(); ++i){
    std::vector<int64_t> slice_offsets_x1, slice_sizes_x1, slice_offsets_x2, slice_sizes_x2, output_offsets, output_sizes;
    if(transpose_x1_){
      slice_offsets_x1 = {0, split_result_.meta_ops_list_list_[nth_graph][i][4], split_result_.meta_ops_list_list_[nth_graph][i][0]};
      slice_sizes_x1 = {B_, split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4], split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0]};
    } else{
      slice_offsets_x1 = {0, split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][4]};
      slice_sizes_x1 = {B_, split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4]};
    }
    if(transpose_x2_){
      slice_offsets_x2 = {0, split_result_.meta_ops_list_list_[nth_graph][i][2], split_result_.meta_ops_list_list_[nth_graph][i][4]};
      slice_sizes_x2 = {B_, split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2], split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4]};
    }else{
      slice_offsets_x2 = {0, split_result_.meta_ops_list_list_[nth_graph][i][4], split_result_.meta_ops_list_list_[nth_graph][i][2]};
      slice_sizes_x2 = {B_, split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4], split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2]};
    }
    output_offsets = {0, split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][2]};
    output_sizes = {B_, split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2]};

    auto sliced_x1 = AddSlice(new_graph, x1_para, slice_offsets_x1, slice_sizes_x1);
    auto sliced_x2 = AddSlice(new_graph, x2_para, slice_offsets_x2, slice_sizes_x2);
    auto batch_matmul = AddBatchMatMul(new_graph, sliced_x1, sliced_x2, output_sizes, transpose_x1_, transpose_x2_);

    CNodePtr inverse_slice;
    if(split_result_.num_output_ == 1){
      inverse_slice = AddInverseSlice(new_graph, batch_matmul, {B_, M_, N_}, output_offsets, output_sizes, split_result_.mode_list_[nth_graph][i]);
    }else{
      output_offsets.insert(output_offsets.begin(), split_result_.to_nth_output_list_[nth_graph][i]);
      output_sizes.insert(output_sizes.begin(), 1);
      auto reshape = AddReshape(new_graph, batch_matmul, output_sizes);
      inverse_slice = AddInverseSlice(new_graph, reshape, {int64_t(split_result_.num_output_), B_, M_, N_}, output_offsets, output_sizes, split_result_.mode_list_[nth_graph][i]);
    }
    nodes_for_inplace.push_back(inverse_slice);
  }

  auto inplace_assign = AddInplaceAssignEx(new_graph, nodes_for_inplace);

  new_graph->set_output(inplace_assign);

  FuncGraphManagerPtr mng = GkUtils::GetFuncGraphManager(new_graph);
  MS_EXCEPTION_IF_NULL(mng);
  (void)InlineInnerFuncGraph(new_graph);

  return new_graph;
}

void SaveMetaOps(const std::string &save_path, const std::vector<std::vector<std::vector<int64_t>>> &meta_ops_list_list,
                 const std::vector<int64_t> &shape, bool transpose_x1, bool transpose_x2,
                 const string &data_type, bool tensor_core) {
  std::ofstream ous(save_path);

  for (const auto &meta_ops_list : meta_ops_list_list) {
    ous << "start";
    ous << "\nshape ";
    for (const auto &s : shape) {
      ous << s << " ";
    }
    ous << "\ntranspose " << int(transpose_x1) << " " << int(transpose_x2);
    ous << "\ndata_type " << data_type;
    ous << "\ntensor_core " << int(tensor_core) << "\n";
    for (const auto &meta_op : meta_ops_list) {
      ous << "meta_op";
      for (const auto &x : meta_op) {
        ous << " " << x;
      }
      ous << "\n";
    }
    ous << "\n";
  }

  ous.close();
}

std::vector<int64_t> GetBatchMatMulShape(const AnfNodePtr &node) {
  auto x1_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);  // shape=(B, M, K)
  auto x2_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 1);  // shape=(B, K, N)
  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);      // shape=(B, M, N)

  if (x1_shape.size() != 3 || x2_shape.size() != 3 || output_shape.size() != 3) {
    MS_LOG(EXCEPTION) << "dims : " << x1_shape << " x " << x2_shape << " = " << output_shape << " not support.";
  }

  int64_t B = output_shape[0];
  int64_t M = output_shape[1];
  int64_t N = output_shape[2];

  bool transpose_x1 = common::AnfAlgo::GetNodeAttr<bool>(node, "transpose_x1");
  // bool transpose_x2 = common::AnfAlgo::GetNodeAttr<bool>(node, "transpose_x2");

  int64_t K;
  if (!transpose_x1) {
    K = x1_shape[2];
  } else {
    K = x1_shape[1];
  }

  std::vector<int64_t> shape = {B, M, N, K};
  return shape;
}

// float profile_for_once(const std::vector<int64_t> shape_with_B) {
//   constexpr auto module_path = "mindspore._extends.sparse_batch_matmul";
//   constexpr auto profile_func = "profile_using_nvprof";

//   constexpr auto profile_meta_ops_path = "profile_meta_ops.txt";

//   SaveMetaOps(profile_meta_ops_path, {{{0, shape_with_B[1], 0, shape_with_B[2], 0, shape_with_B[3], 0}}}, shape_with_B);
//   auto ret = python_adapter::CallPyFn(module_path, profile_func, profile_meta_ops_path);
//   float cost_value = py::cast<float>(ret);
//   return cost_value;
// }

// float profile_for_once(int64_t batch_size, const std::vector<int64_t> &shape_) {
//   if (shape_.size() != 3) {
//     std::cout << "Error. The dimension of cube shape_(without B) should be 3" << std::endl;
//     assert(-1);
//   }
//   std::vector<int64_t> shape_with_B(shape_);
//   shape_with_B.insert(shape_with_B.begin(), batch_size);
//   return profile_for_once(shape_with_B);
// }

std::vector<std::vector<std::vector<int64_t>>> ConvertToMetaOpsList(
  const std::vector<std::vector<Cube>> &cubes_list_list) {
  std::vector<std::vector<std::vector<int64_t>>> meta_ops_list_list;
  // int overlap_type;
  for (int i = 0; i < (int)cubes_list_list.size(); ++i) {
    std::vector<std::vector<int64_t>> meta_ops_list;
    for (int j = 0; j < (int)cubes_list_list[i].size(); ++j) {
      // overlap_type = 0;
      // cannot use size_t m!
      meta_ops_list.push_back({cubes_list_list[i][j].get_top(), cubes_list_list[i][j].get_bottom(),
                               cubes_list_list[i][j].get_left(), cubes_list_list[i][j].get_right(),
                               cubes_list_list[i][j].get_front(), cubes_list_list[i][j].get_back(), 1});
    }
    meta_ops_list_list.push_back(meta_ops_list);
  }
  return meta_ops_list_list;
}

// void RenderMetaOps(const std::vector<std::vector<std::vector<int64_t>>> &meta_ops_list_list,
//                    const std::vector<int64_t> &shape,
//                    const std::string &rendering_meta_ops_path ,
//                    const std::string &rendering_result_path) {
//   constexpr auto module_path = "mindspore._extends.sparse_batch_matmul";
//   constexpr auto render_func = "render_meta_ops_from_file";
//   constexpr auto render_func_Imask = "render_meta_ops_Imask_from_file";
//   const std::string rendering_result_path_Imask = "rendering_meta_Imask_ops.jpg";

//   SaveMetaOps(rendering_meta_ops_path, meta_ops_list_list, shape);
//   python_adapter::CallPyFn(module_path, render_func, rendering_meta_ops_path, rendering_result_path);
//   python_adapter::CallPyFn(module_path, render_func_Imask, rendering_meta_ops_path, rendering_result_path_Imask);
// }

void ReplaceSparseBatchMatMul(const FuncGraphPtr &graph, const AnfNodePtr &node) {
  auto shape = GetBatchMatMulShape(node);
  // Initialize masks
  auto x1_mask_tensor_ptr = std::dynamic_pointer_cast<tensor::Tensor>(GetCNodePrimitive(node)->GetAttr("x1_mask"));
  std::vector<bool> x1_mask(static_cast<bool*>(x1_mask_tensor_ptr->data_c()), static_cast<bool*>(x1_mask_tensor_ptr->data_c()) + x1_mask_tensor_ptr->DataSize());
  auto x2_mask_tensor_ptr = std::dynamic_pointer_cast<tensor::Tensor>(GetCNodePrimitive(node)->GetAttr("x2_mask"));
  std::vector<bool> x2_mask(static_cast<bool*>(x2_mask_tensor_ptr->data_c()), static_cast<bool*>(x2_mask_tensor_ptr->data_c()) + x2_mask_tensor_ptr->DataSize());
  auto output_mask_tensor_ptr = std::dynamic_pointer_cast<tensor::Tensor>(GetCNodePrimitive(node)->GetAttr("output_mask"));
  std::vector<bool> output_mask(static_cast<bool*>(output_mask_tensor_ptr->data_c()), static_cast<bool*>(output_mask_tensor_ptr->data_c()) + output_mask_tensor_ptr->DataSize());
  // auto x1_mask = common::AnfAlgo::GetNodeAttr<std::vector<bool>>(node, "x1_mask");
  // auto x2_mask = common::AnfAlgo::GetNodeAttr<std::vector<bool>>(node, "x2_mask");
  // auto output_mask = common::AnfAlgo::GetNodeAttr<std::vector<bool>>(node, "output_mask");
  auto granularity = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "granularity");
  bool transpose_x1 = common::AnfAlgo::GetNodeAttr<bool>(node, "transpose_x1");
  bool transpose_x2 = common::AnfAlgo::GetNodeAttr<bool>(node, "transpose_x2");

  // std::cout << "To come into Spliter " << std::endl;
  /**  Case 1: Split Strategy based  on block;
   **/
  SplitResult split_result;
  Square_Spliter square_spliter(x1_mask, x2_mask, output_mask, shape, granularity, transpose_x1, transpose_x2);
  square_spliter.split(split_result);
  //############ a case ##########
  // cubes_list_list.clear();
  // Cube c1(0,128,0,16,0,64);
  // Cube c2(0,128,0,16,64,128);
  // Cube c3(0,128,16,32,0,64);
  // Cube c4(0,128,16,48,0,128);
  // Cube c5(0,128,32,48,128,256);
  // Cube c6(0,128,48,64,0,128);
  // std::vector<Cube> cubes_list1;
  // cubes_list1.push_back(c1);
  // cubes_list1.push_back(c2);
  // cubes_list1.push_back(c3);
  // cubes_list1.push_back(c4);
  // cubes_list1.push_back(c5);
  // cubes_list1.push_back(c6);
  // cubes_list_list.push_back(cubes_list1);
  //##########################################
  // int graph_number;
  // auto reduce_list = FindOverlap(cubes_list_list, graph_number);

  auto meta_ops_list_list = ConvertToMetaOpsList(split_result.meta_ops_list_list_);
  // RenderMetaOps(meta_ops_list_list, shape);

  // std::cout << "the size of  meta_ops_list_list is  " << split_result.meta_ops_list_list_.size() << '\n';
  // for (size_t i = 0; i < split_result.meta_ops_list_list_.size(); i++) {
  //   std::cout << "the size of  meta_ops_list_list[" << i << "] is  " << split_result.meta_ops_list_list_[i].size() << '\n';
  //   // for(size_t j=0; j < split_result.meta_ops_list_list_[i].size(); ++j){
  //   //   std::cout << split_result.meta_ops_list_list_[i][j] << std::endl;
  //   // }
  // }

  SparseBatchMatMulReplacer replacer(graph, node, split_result);
  replacer.Replace();
}

FuncGraphPtr SparseConv2DReplacer::CreateReduceSumSubgraph(){
  FuncGraphPtr new_graph = std::make_shared<FuncGraph>();
  ParameterPtr x1_para = new_graph->add_parameter();

  x1_para->set_abstract(std::make_shared<abstract::AbstractTensor>(
    TypeIdToType(type_),
    std::make_shared<abstract::Shape>(std::vector<int64_t>{int64_t(split_result_.num_output_), B_, OH_, OW_, OC_})));

  auto reduce_sum = AddReduceSum(new_graph, x1_para, {B_, OH_, OW_, OC_}, false, 0);
  new_graph->set_output(reduce_sum);

  FuncGraphManagerPtr mng = GkUtils::GetFuncGraphManager(new_graph);
  MS_EXCEPTION_IF_NULL(mng);
  (void)InlineInnerFuncGraph(new_graph);

  return new_graph;
}

FuncGraphPtr SparseConv2DReplacer::CreateSubgraph(size_t nth_graph){
  if(is_ascend_){
    return CreateSubgraphAscend(nth_graph);
  }else{
    return CreateSubgraphGpu(nth_graph);
  }
}

FuncGraphPtr SparseConv2DReplacer::CreateSubgraphAscend(size_t nth_graph){
  return CreateSubgraphGpu(nth_graph);
}

FuncGraphPtr SparseConv2DReplacer::CreateSubgraphGpu(size_t nth_graph){
  // std::cout << "SparseConv2DReplacer::CreateSubgraphGpu(" << nth_graph << ")" << std::endl;
  FuncGraphPtr new_graph = std::make_shared<FuncGraph>();
  ParameterPtr x1_para = new_graph->add_parameter();
  x1_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{B_, IH_, IW_, IC_})));
  ParameterPtr x2_para = new_graph->add_parameter();
  // x2_para->set_abstract(x2_node_->abstract());
    x2_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{squeeze_OC_, squeeze_KH_, squeeze_KW_, squeeze_IC_})));
  ParameterPtr x3_para = new_graph->add_parameter();
  if(split_result_.num_output_ == 1){
    // x3_para->set_abstract(origin_node_->abstract());
    x3_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{B_, OH_, OW_, OC_})));
  }else{
    x3_para->set_abstract(
      std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{int64_t(split_result_.num_output_), B_, OH_, OW_, OC_})));
  }

  std::vector<ParameterPtr> index_paras;
  std::vector<int64_t> nth_para(3, -1);
  if(split_result_.reorder_index_list_.size() > 0){
    for(size_t i=0; i<split_result_.reorder_index_list_.size(); ++i){
      auto para = new_graph->add_parameter();
      size_t axis = std::get<0>(split_result_.reorder_index_list_[i]);
      int64_t size = std::get<2>(split_result_.reorder_index_list_[i]).size();
      para->set_abstract(
        std::make_shared<abstract::AbstractTensor>(TypeIdToType(kNumberTypeUInt16),
                                                  std::make_shared<abstract::Shape>(
                                                    std::vector<int64_t>{size})));
      index_paras.push_back(para);
      nth_para[axis] = int64_t(index_paras.size()) - 1;
    }
  }

  // for(size_t i=0; i<nth_para.size(); ++i){
  //   std::cout << "axis=" << i << ": (" << nth_para[i].first << ", " << nth_para[i].second << ")" << std::endl;
  // }

  // -------------------- input layout transform ---------------------------
  // std::cout << "input layout transform" << std::endl;
  auto im2col_input = AddIm2Col(new_graph, x1_para, {B_, OH_, OW_, KH_, KW_, IC_}, conv_pads_, conv_strides_);
  auto reshape_input = AddReshape(new_graph, im2col_input, {B_, OH_*OW_, KH_*KW_*IC_});

  auto reordered_input = reshape_input;
  for(size_t j=0; j<split_result_.reorder_index_list_.size(); ++j){
    size_t axis = std::get<0>(split_result_.reorder_index_list_[j]);
    if(axis == 1) continue;
    size_t granularity = std::get<1>(split_result_.reorder_index_list_[j]);
    // auto index_para = index_paras[nth_para[axis].first];
    auto index_para = index_paras[nth_para[axis]];
    if(axis == 0){
      reordered_input = AddReorder(new_graph, reordered_input, index_para, 1, granularity);
    }else if(axis == 2){
      reordered_input = AddReorder(new_graph, reordered_input, index_para, 2, granularity);
    }
  }

  if(squeeze_weight_){
    if(sparsity_pattern_ == "channel_wise" || sparsity_pattern_ == "pcnn"){
      if(split_result_.reorder_index_list_.size() > 0){
        size_t axis = std::get<0>(split_result_.reorder_index_list_[0]);
        assert(axis == 2);
        reordered_input = AddSlice(new_graph, reordered_input, {0, 0, 0}, {B_, OH_*OW_, squeeze_KH_*squeeze_KW_*squeeze_IC_});
      }
    }
  }

  auto pad_input = reordered_input;
  if(split_result_.pads_[0] != 0 || split_result_.pads_[2] != 0){
    pad_input = AddPad(new_graph, pad_input, {0, 0, 0, split_result_.pads_[0], 0, split_result_.pads_[2]}, {B_, OH_*OW_ + split_result_.pads_[0], KH_*KW_*squeeze_IC_ + split_result_.pads_[2]});
  }

  // -------------------- weight layout transform ---------------------------
  // std::cout << "weight layout transform " << std::endl;
  auto reshape_weight = AddReshape(new_graph, x2_para, {1, squeeze_OC_, squeeze_KH_*squeeze_KW_*squeeze_IC_});

  auto reordered_weight = reshape_weight;
  if(!squeeze_weight_){
    for(size_t j=0; j<split_result_.reorder_index_list_.size(); ++j){
      size_t axis = std::get<0>(split_result_.reorder_index_list_[j]);
      if(axis == 0) continue;
      size_t granularity = std::get<1>(split_result_.reorder_index_list_[j]);
      assert(axis == 0 || axis == 1 || axis == 2);
      // auto index_para = index_paras[nth_para[axis].first];
      auto index_para = index_paras[nth_para[axis]];
      if(axis == 1){
        reordered_weight = AddReorder(new_graph, reordered_weight, index_para, 1, granularity);
      }else if(axis == 2){
        reordered_weight = AddReorder(new_graph, reordered_weight, index_para, 2, granularity);
      }
    }
  }

  auto pad_weight = reordered_weight;
  if(split_result_.pads_[1] != 0 || split_result_.pads_[2] != 0){
    pad_weight = AddPad(new_graph, reordered_weight, {0, 0, 0, split_result_.pads_[1], 0, split_result_.pads_[2]}, {1, squeeze_OC_ + split_result_.pads_[1], squeeze_KH_*squeeze_KW_*squeeze_IC_*squeeze_IC_ + split_result_.pads_[2]});
  }

  // -------------------- sliced batch matmul ---------------------------
  std::vector<AnfNodePtr> nodes_for_inplace = {x3_para};
  for(size_t i=0; i<split_result_.meta_ops_list_list_[nth_graph].size(); ++i){
    std::vector<int64_t> slice_offsets_input = {0, split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][4]};
    std::vector<int64_t> slice_sizes_input = {B_, split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4]};

    std::vector<int64_t> slice_offsets_weight = {0, split_result_.meta_ops_list_list_[nth_graph][i][2], split_result_.meta_ops_list_list_[nth_graph][i][4]};
    std::vector<int64_t> slice_sizes_weight = {1, split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2], split_result_.meta_ops_list_list_[nth_graph][i][5] - split_result_.meta_ops_list_list_[nth_graph][i][4]};

    std::vector<int64_t> output_offsets = {0, split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][2]};
    std::vector<int64_t> output_sizes = {B_, split_result_.meta_ops_list_list_[nth_graph][i][1] - split_result_.meta_ops_list_list_[nth_graph][i][0], split_result_.meta_ops_list_list_[nth_graph][i][3] - split_result_.meta_ops_list_list_[nth_graph][i][2]};

    auto sliced_input = AddSlice(new_graph, pad_input, slice_offsets_input, slice_sizes_input);
    auto sliced_weight = AddSlice(new_graph, pad_weight, slice_offsets_weight, slice_sizes_weight);

    auto broadcast_weight = AddBroadcastTo(new_graph, sliced_weight, {B_, slice_sizes_weight[1], slice_sizes_weight[2]});
    auto batch_matmul = AddBatchMatMul(new_graph, sliced_input, broadcast_weight, output_sizes, false, true);

  // -------------------- output layout transform ---------------------------
    // std::cout << "output layout transform" << std::endl;
    std::vector<int64_t> output_shape = {B_, OH_*OW_ + split_result_.pads_[0], squeeze_OC_+split_result_.pads_[1]};
    if(split_result_.num_output_ > 1){
      output_offsets.insert(output_offsets.begin(), split_result_.to_nth_output_list_[nth_graph][i]);
      output_sizes.insert(output_sizes.begin(), 1);
      output_shape.insert(output_shape.begin(), int64_t(split_result_.num_output_));
      batch_matmul = AddReshape(new_graph, batch_matmul, output_sizes);
    }
    auto inverse_slice = AddInverseSlice(new_graph, batch_matmul, output_shape, output_offsets, output_sizes, split_result_.mode_list_[nth_graph][i]);
    
    auto sliced_output = inverse_slice;
    if(split_result_.pads_[0] != 0 || split_result_.pads_[1] != 0){
      if(split_result_.num_output_ > 1){
        sliced_output = AddSlice(new_graph, inverse_slice, {0, 0, 0, 0}, {int64_t(split_result_.num_output_), B_, OH_*OW_, squeeze_OC_});
      }else{
        sliced_output = AddSlice(new_graph, inverse_slice, {0, 0, 0}, {B_, OH_*OW_, squeeze_OC_});
      }
    }

    if(squeeze_weight_){
      if(sparsity_pattern_ == "filter_wise"){
        if(split_result_.num_output_ > 1){
          sliced_output = AddInverseSlice(new_graph, sliced_output, 
                  {int64_t(split_result_.num_output_), B_, OH_*OW_, OC_}, 
                  {0, 0, 0, 0}, 
                  {int64_t(split_result_.num_output_), B_, OH_*OW_, squeeze_OC_}, 0);
        }else{
          sliced_output = AddInverseSlice(new_graph, sliced_output, 
                  {B_, OH_*OW_, OC_}, 
                  {0, 0, 0}, 
                  {B_, OH_*OW_, squeeze_OC_}, 0);
        }
      }
    }

    auto reordered_output = sliced_output;
    for(size_t j=0; j<split_result_.reorder_index_list_.size(); ++j){
      size_t axis = std::get<0>(split_result_.reorder_index_list_[j]);
      if(axis == 2) continue;
      size_t granularity = std::get<1>(split_result_.reorder_index_list_[j]);
      // auto index_para = index_paras[nth_para[axis].second];
      auto index_para = index_paras[nth_para[axis]];
      std::cout << index_para->fullname_with_scope() << std::endl;
      if(axis == 0){
        reordered_output = AddReorder(new_graph, reordered_output, index_para, output_shape.size() - 2, granularity);
      }else if(axis == 1){
        reordered_output = AddReorder(new_graph, reordered_output, index_para, output_shape.size() - 1, granularity);
      }
    }

    if(split_result_.num_output_ > 1){
      output_shape = {int64_t(split_result_.num_output_), B_, OH_, OW_, OC_};
    }else{
      output_shape = {B_, OH_, OW_, OC_};
    }
    auto reshape_output = AddReshape(new_graph, reordered_output, output_shape);

    nodes_for_inplace.push_back(reshape_output);
  }
  auto inplace_assign = AddInplaceAssignEx(new_graph, nodes_for_inplace);

  new_graph->set_output(inplace_assign);

  FuncGraphManagerPtr mng = GkUtils::GetFuncGraphManager(new_graph);
  MS_EXCEPTION_IF_NULL(mng);
  (void)InlineInnerFuncGraph(new_graph);

  return new_graph;
}

SparseConv2DReplacer::SparseConv2DReplacer(const FuncGraphPtr &graph, const AnfNodePtr &node, const SplitResult &split_result)
  : Replacer(graph, node, split_result){
  input_node_ = common::AnfAlgo::GetInputNode(node->cast<CNodePtr>(), 0);
  weight_node_ = common::AnfAlgo::GetInputNode(node->cast<CNodePtr>(), 1);
  conv_strides_ = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "strides");
  conv_pads_ = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "pads");
  squeeze_weight_ = common::AnfAlgo::GetNodeAttr<bool>(node, "squeeze_weight");
  sparsity_pattern_ = common::AnfAlgo::GetNodeAttr<std::string>(node, "sparsity_pattern");

  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);   // shape=(B, IH, IW, IC)
  auto weight_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 1);  // shape=(OC, KH, KW, IC)
  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);          // shape=(B, OH, OW, OC)

  B_ = input_shape[0];
  IH_ = input_shape[1];
  IW_ = input_shape[2];
  IC_ = input_shape[3];
  OH_ = output_shape[1];
  OW_ = output_shape[2]; 
  OC_ = output_shape[3];

  squeeze_OC_ = weight_shape[0]; 
  squeeze_IC_ = weight_shape[3];
  squeeze_KH_ = weight_shape[1]; 
  squeeze_KW_ = weight_shape[2]; 
  auto kernel_size = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "kernel_size");
  KH_ = kernel_size[0];
  KW_ = kernel_size[1];
  // KH_ = weight_shape[1]; 
  // KW_ = weight_shape[2];

  is_ascend_ = false;
}

void SparseConv2DReplacer::Replace(){
  std::vector<FuncGraphPtr> subgraphs;
  for (size_t i = 0; i < split_result_.meta_ops_list_list_.size(); ++i) {
    auto new_subgraph = CreateSubgraph(i);
    new_subgraph->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue("SparseConv2D_Kernel" + std::to_string(i)));
    new_subgraph->set_attr("layout_transform", MakeValue("on"));
    subgraphs.push_back(new_subgraph);
  }
  ValueNodePtr zero_node;
  if(split_result_.num_output_ == 1){
    zero_node = AddZeroNode({B_, OH_, OW_, OC_});
  }else{
    zero_node = AddZeroNode({int64_t(split_result_.num_output_), B_, OH_, OW_, OC_});
  }

  std::vector<ValueNodePtr> reorder_index_values;
  for(size_t i=0; i<split_result_.reorder_index_list_.size(); ++i){
    // size_t axis = std::get<0>(split_result_.reorder_index_list_[i]);
    auto index_value = AddIndexValue(std::get<2>(split_result_.reorder_index_list_[i]));
    reorder_index_values.push_back(index_value);
  }

  CNodePtr fused_node, update_state_node, load_node;
  for (size_t i = 0; i < subgraphs.size(); ++i) {
    std::vector<AnfNodePtr> subgraph_inputs = {input_node_, weight_node_, zero_node};
    subgraph_inputs.insert(subgraph_inputs.end(), reorder_index_values.begin(), reorder_index_values.end());
    if (i == 0) {
      fused_node = AddCNodeByFuncGraph(graph_, subgraphs[0], subgraph_inputs);
      auto monad_node = AddMonadNode();
      update_state_node = AddUpdateState(graph_, monad_node, fused_node);
    } else {
      fused_node = AddCNodeByFuncGraph(graph_, subgraphs[i], subgraph_inputs);
      update_state_node = AddUpdateState(graph_, update_state_node, fused_node);
    }
    load_node = AddLoadNode(graph_, zero_node, update_state_node);
  }

  if(split_result_.num_output_ == 1){
    ProcessOriginCNodeUser(graph_, load_node, origin_node_);
  }else{
    auto reduce_sum_subgraph = CreateReduceSumSubgraph();
    reduce_sum_subgraph->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue("ReduceSum_Kernel"));
    auto reduce_sum = AddCNodeByFuncGraph(graph_, reduce_sum_subgraph, {load_node});
    ProcessOriginCNodeUser(graph_, reduce_sum, origin_node_);
  }
  graphkernel::GkUtils::UpdateFuncGraphManager(graph_->manager(), graph_);
}

std::vector<bool> Im2ColForMask(const std::vector<bool> &src_mask, const std::vector<int64_t> &src_shape, const std::vector<int64_t> &dst_shape, const std::vector<int64_t> &strides, const std::vector<int64_t> &pads){
  int64_t dst_size = 1;
  for(const auto &x: dst_shape) dst_size *= x;
  std::vector<bool> dst_mask(dst_size, true);
  int64_t IH = src_shape[0], IW = src_shape[1], IC = src_shape[2];
  int64_t OH = dst_shape[0], OW = dst_shape[1], KH = dst_shape[2], KW = dst_shape[3];
  int64_t pad_top = pads[0], pad_left = pads[2];
  int64_t stride_h = strides[0], stride_w = strides[1];
  for(int64_t oh=0; oh < OH; ++oh){
    for(int64_t ow=0; ow < OW; ++ow){
      for(int64_t kh=0; kh < KH; ++kh){
        for(int64_t kw=0; kw < KW; ++kw){
          for(int64_t ic=0; ic < IC; ++ic){
            int64_t ih = oh * stride_h + kh;
            int64_t iw = ow * stride_w + kw;
            if(ih < pad_top || ih >= IH - pad_top || iw < pad_left || iw >= IW - pad_left){
              continue;
            }else{
              int64_t dst_index = oh * (OW * KH * KW * IC) 
                                + ow * (KH * KW * IC)
                                + kh * (KW * IC)
                                + kw * IC
                                + ic;
              int64_t src_index = ih * (IW * IC) + iw * IC + ic;
              dst_mask[dst_index] = src_mask[src_index];
            }
          }
        }
      }
    }
  }
  return dst_mask;
}

std::vector<std::tuple<size_t, size_t, std::vector<uint16_t>>> GenerateReorderIndex(std::vector<bool> &X1_mask, std::vector<bool> &X2_mask, std::vector<bool> &O_mask, const std::vector<int64_t> &shape, const std::vector<int64_t> &granularity, bool squeeze_mask){
  // std::cout << "generate_reorder_index()" << std::endl;
  // X1_mask = (M, K), X2_mask = (N, K), O_mask = (M, N)
  int64_t M = shape[0], N = shape[1], K = shape[2];

  auto transfer_2d = [](const std::vector<bool> &mask_1d, int64_t rows, int64_t cols){
    std::vector<std::vector<bool>> mask_2d(rows, std::vector<bool>(cols));
    for(int64_t i=0; i<rows; ++i){
      for(int64_t j=0; j<cols; ++j){
        mask_2d[i][j] = mask_1d[i*cols + j];
      }
    }
    return mask_2d;
  };

  auto X1_mask_2d = transfer_2d(X1_mask, M, K);
  auto X2_mask_2d = transfer_2d(X2_mask, N, K);
  auto O_mask_2d = transfer_2d(O_mask, M, N);

  std::vector<std::vector<std::vector<bool>>> dim3_mask(M, X2_mask_2d);
  for (int64_t i = 0; i < M; i++) {
    for (int64_t j = 0; j < N; j++) {
      for (int64_t k = 0; k < K; k++) {
        dim3_mask[i][j][k] = (X1_mask_2d[i][k] && dim3_mask[i][j][k]);
      }
    }
  }

  for (int64_t i = 0; i < M; i++) {
    for (int64_t j = 0; j < N; j++) {
      for (int64_t k = 0; k < K; k++) {
        dim3_mask[i][j][k] = (O_mask_2d[i][j] && dim3_mask[i][j][k]);
      }
    }
  }

  std::vector<bool> M_layer_mask(M);
  for(int64_t i=0; i < M; ++i){
    bool all_zero = true;
    for(int64_t j=0; j < N; ++j){
      if(!all_zero) break;
      for(int64_t k=0; k < K; ++k){
        if(dim3_mask[i][j][k]){
          all_zero = false;
          break;
        }
      }
    }
    M_layer_mask[i] = !all_zero;
  }

  // std::cout << "M_layer_mask:" << std::endl;
  // for(int64_t i=0; i<M; ++i){
  //   std::cout << int(M_layer_mask[i]) << " ";
  // }
  // std::cout << std::endl;

  

  std::vector<bool> N_layer_mask(N);
  for(int64_t i=0; i < N; ++i){
    bool all_zero = true;
    for(int64_t j=0; j < M; ++j){
      if(!all_zero) break;
      for(int64_t k=0; k < K; ++k){
        if(dim3_mask[j][i][k]){
          all_zero = false;
          break;
        }
      }
    }
    N_layer_mask[i] = !all_zero;
  }

  // std::cout << "N_layer_mask:" << std::endl;
  // for(int64_t i=0; i<N_; ++i){
  //   std::cout << int(N_layer_mask[i]) << " ";
  // }
  // std::cout << std::endl;

  std::vector<bool> K_layer_mask(K);
  for(int64_t i=0; i < K; ++i){
    bool all_zero = true;
    for(int64_t j=0; j < M; ++j){
      if(!all_zero) break;
      for(int64_t k=0; k < N; ++k){
        if(dim3_mask[j][k][i]){
          all_zero = false;
          break;
        }
      }
    }
    K_layer_mask[i] = !all_zero;
  }

  // std::cout << "K_layer_mask:" << std::endl;
  // for(int64_t i=0; i<K; ++i){
  //   std::cout << int(K_layer_mask[i]) << " ";
  // }
  // std::cout << std::endl;
 
  auto get_reorder = [](const std::vector<bool> &mask){
    std::vector<uint16_t> zero_list, non_zero_list;
    for(size_t i=0; i<mask.size(); ++i){
      if(mask[i]){
        non_zero_list.push_back(static_cast<uint16_t>(i));
      }else{
        zero_list.push_back(static_cast<uint16_t>(i));
      }
    }
    if(double(zero_list.size()) / mask.size() < 0.5){
      return std::vector<uint16_t>();
    }
    non_zero_list.insert(non_zero_list.end(), zero_list.begin(), zero_list.end());
    return non_zero_list;
  };

  std::vector<std::tuple<size_t, size_t, std::vector<uint16_t>>> reorder_index_list;
  auto reorder_index_M = get_reorder(M_layer_mask);
  if(reorder_index_M.size() > 0){
    reorder_index_list.push_back({0, granularity[0], std::move(reorder_index_M)});
  }
  
  auto reorder_index_N = get_reorder(N_layer_mask);
  std::cout << std::endl;
  if(reorder_index_N.size() > 0){
    reorder_index_list.push_back({1, granularity[1], std::move(reorder_index_N)});
  }

  auto reorder_index_K = get_reorder(K_layer_mask);
  if(reorder_index_K.size() > 0){
    reorder_index_list.push_back({2, granularity[2], std::move(reorder_index_K)});
  }

  // for(size_t i=0; i<reorder_index_list.size(); ++i){
  //   auto axis = std::get<0>(reorder_index_list[i]);
  //   auto granularity = std::get<1>(reorder_index_list[i]);
  //   std::cout << "------------------reorder axis = " << axis << "-- granularity = " <<  granularity << "-----------------" << std::endl;
  //   for(const auto &x: std::get<2>(reorder_index_list[i])){
  //     std::cout << x << " ";
  //   }
  //   std::cout << std::endl;
  // }

  auto reorder_mask = [](std::vector<std::vector<bool>> &origin_mask, const std::vector<uint16_t> &index, int axis){
    assert(axis == 0 || axis == 1);
    size_t rows = origin_mask.size(), cols = origin_mask[0].size();
    std::vector<std::vector<bool>> mask_reordered(rows, std::vector<bool>(cols));
    for(size_t i=0; i<rows; ++i){
      for(size_t j=0; j<cols; ++j){
        if(axis == 0){
          mask_reordered[i][j] = origin_mask[index[i]][j];
        }else if(axis == 1){
          mask_reordered[i][j] = origin_mask[i][index[j]];
        }
      }
    }
    swap(origin_mask, mask_reordered);
  };

  // std::cout << "before reorder: " << std::endl;
  // show_masks();

  if(reorder_index_list.size() > 0){
    for(size_t i=0; i<reorder_index_list.size(); ++i){
      auto axis = std::get<0>(reorder_index_list[i]);
      if(axis == 0){
        reorder_mask(X1_mask_2d, std::get<2>(reorder_index_list[i]), 0);
        reorder_mask(O_mask_2d, std::get<2>(reorder_index_list[i]), 0);
      }else if(axis == 1){
        reorder_mask(X2_mask_2d, std::get<2>(reorder_index_list[i]), 0);
        reorder_mask(O_mask_2d, std::get<2>(reorder_index_list[i]), 1);
      }else if(axis == 2){
        reorder_mask(X1_mask_2d, std::get<2>(reorder_index_list[i]), 1);
        reorder_mask(X2_mask_2d, std::get<2>(reorder_index_list[i]), 1);
      }
    }
  }

  auto remove_zero = [](std::vector<std::vector<bool>> &mask_2d, int axis){
    size_t rows = mask_2d.size(), cols = mask_2d[0].size();
    std::vector<std::vector<bool>> new_mask_2d;
    if(axis == 0){
      for(size_t i=0; i<rows; ++i){
        bool all_zero = true;
        for(size_t j=0; j<cols; ++j){
          if(mask_2d[i][j]){
            all_zero = false;
            break;
          }
        }
        if(!all_zero){
          new_mask_2d.push_back(mask_2d[i]);
        }
      }
    }else if(axis == 1){
      new_mask_2d.resize(rows);
      for(size_t i=0; i<cols; ++i){
        bool all_zero = true;
        for(size_t j=0; j<rows; ++j){
          if(mask_2d[j][i]){
            all_zero = false;
            break;
          }
        }
        if(!all_zero){
          for(size_t j=0; j<rows; ++j){
            new_mask_2d[j].push_back(mask_2d[j][i]);
          }
        }
      }
    }
    swap(mask_2d, new_mask_2d);
  };

  if(squeeze_mask){
    remove_zero(X1_mask_2d, 0);
    remove_zero(X1_mask_2d, 1);
    remove_zero(X2_mask_2d, 0);
    remove_zero(X2_mask_2d, 1);
    remove_zero(O_mask_2d, 0);
    remove_zero(O_mask_2d, 1);
  }

  auto transfer_1d = [](const std::vector<std::vector<bool>> &mask_2d){
    size_t rows = mask_2d.size(), cols = mask_2d[0].size();
    std::vector<bool> mask_1d(rows * cols);
    for(size_t i=0; i<rows; ++i){
      for(size_t j=0; j<cols; ++j){
        mask_1d[i*cols+j] = mask_2d[i][j];
      }
    }
    return mask_1d;
  };

  X1_mask = transfer_1d(X1_mask_2d);
  X2_mask = transfer_1d(X2_mask_2d);
  O_mask = transfer_1d(O_mask_2d);

  return reorder_index_list;
}c

void ReplaceSparseConv2D(const FuncGraphPtr &graph, const AnfNodePtr &node) {
  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);   // shape=(B, IH, IW, IC)
  auto weight_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 1);  // shape=(OC, KH, KW, IC)
  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);          // shape=(B, OH, OW, OC)

  int64_t IH = input_shape[1], IW = input_shape[2], IC = input_shape[3];
  int64_t OH = output_shape[1], OW = output_shape[2], OC = output_shape[3];
  auto kernel_size = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "kernel_size");
  int64_t KH = kernel_size[0], KW = kernel_size[1];
  int64_t squeeze_OC = weight_shape[0], squeeze_IC = weight_shape[3];
  int64_t squeeze_KH = weight_shape[1], squeeze_KW = weight_shape[2];
  // int64_t KH = weight_shape[1], KW = weight_shape[2];

  // Initialize masks
  auto input_mask_tensor_ptr = std::dynamic_pointer_cast<tensor::Tensor>(GetCNodePrimitive(node)->GetAttr("input_mask"));
  std::vector<bool> input_mask(static_cast<bool*>(input_mask_tensor_ptr->data_c()), static_cast<bool*>(input_mask_tensor_ptr->data_c()) + input_mask_tensor_ptr->DataSize());
  auto weight_mask_tensor_ptr = std::dynamic_pointer_cast<tensor::Tensor>(GetCNodePrimitive(node)->GetAttr("weight_mask"));
  std::vector<bool> weight_mask(static_cast<bool*>(weight_mask_tensor_ptr->data_c()), static_cast<bool*>(weight_mask_tensor_ptr->data_c()) + weight_mask_tensor_ptr->DataSize());
  auto output_mask_tensor_ptr = std::dynamic_pointer_cast<tensor::Tensor>(GetCNodePrimitive(node)->GetAttr("output_mask"));
  std::vector<bool> output_mask(static_cast<bool*>(output_mask_tensor_ptr->data_c()), static_cast<bool*>(output_mask_tensor_ptr->data_c()) + output_mask_tensor_ptr->DataSize());

  // auto input_mask = common::AnfAlgo::GetNodeAttr<std::vector<bool>>(node, "input_mask");
  // auto weight_mask = common::AnfAlgo::GetNodeAttr<std::vector<bool>>(node, "weight_mask"); 
  // auto output_mask = common::AnfAlgo::GetNodeAttr<std::vector<bool>>(node, "output_mask"); 
  auto strides = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "strides");
  auto pads = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "pads");
  auto squeeze_weight = common::AnfAlgo::GetNodeAttr<bool>(node, "squeeze_weight");
  // auto sparsity_pattern = common::AnfAlgo::GetNodeAttr<bool>(node, "sparsity_pattern"); 

  auto new_input_mask = Im2ColForMask(input_mask, {IH, IW, IC}, {OH, OW, KH, KW, IC}, strides, pads);
  SplitResult split_result;
  split_result.reorder_index_list_ = GenerateReorderIndex(new_input_mask, weight_mask, output_mask, {OH*OW, OC, KH*KW*IC}, {1, 1, 1}, squeeze_weight);
  // std::cout << "GenerateReorderIndex: " << split_result.reorder_index_list_.size() << std::endl;
  split_result.shape_ = {1, OH*OW, squeeze_OC, squeeze_KH*squeeze_KW*squeeze_IC};

  Square_Spliter square_spliter(new_input_mask, weight_mask, output_mask, split_result.shape_, {1, 1, 1}, false, true);
  square_spliter.split(split_result);

  // for(size_t i=0; i<split_result.meta_ops_list_list_.size(); ++i){
  //   std::cout << "------------kernel " << i <<  " --------------" << std::endl;
  //   for(size_t j=0; j<split_result.meta_ops_list_list_[i].size(); ++j){
  //     std::cout << split_result.meta_ops_list_list_[i][j] << std::endl;
  //   }
  // }
  // std::cout << "===============================" << std::endl;

  SparseConv2DReplacer replacer(graph, node, split_result);
  replacer.Replace();
}

bool SparseOpSplit::Run(const FuncGraphPtr &func_graph) {
  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(func_graph);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto mng = kernel_graph->manager();
  if (mng == nullptr) {
    mng = Manage(kernel_graph, true);
    kernel_graph->set_manager(mng);
  }

  bool changed = false;

  auto topo_nodes = TopoSort(kernel_graph->get_return());
  auto sparse_batch_matmul = std::make_shared<Primitive>("SparseBatchMatMul");
  auto sparse_conv2d = std::make_shared<Primitive>("SparseConv2D");
  for (const auto &node : topo_nodes) {
    if (IsPrimitiveCNode(node, sparse_batch_matmul)) {
      ReplaceSparseBatchMatMul(func_graph, node);
      changed = true;
    }else if(IsPrimitiveCNode(node, sparse_conv2d)){
      ReplaceSparseConv2D(func_graph, node);
      changed = true;
    }
  }

  if (changed) {
    mng->RemoveRoots();
    mng->KeepRoots({func_graph});
  }

  return changed;
}
}  // namespace graphkernel
}  // namespace mindspore
