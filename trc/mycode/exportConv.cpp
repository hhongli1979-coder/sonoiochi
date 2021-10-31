std::unique_ptr<schema::CNodeT> ExportConv::CreateNode(Node *node,std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
  ConvM *conv = static_cast<ConvM *>(node);
  auto convNode = std::make_unique<schema::CNodeT>();
  convNode->primitive = std::make_unique<schema::PrimitiveT>();
  convNode->primitive->value.type = schema::PrimitiveType_Conv2DFusion;
  prim1 = new schema::Conv2DFusionT;
  prim1->pad_mode = schema::PadMode_SAME;
  prim1->format = schema::Format_NHWC;
  prim1->stride = conv->stride_;
  prim1->kernel_size = conv->kernel_size_;
  prim1->dilation = conv->diletion_;
  prim1->out_channel = conv->out_channel_;
  prim1->in_channel = conv->in_channel_;
  convNode->primitive->value.value = prim1;
  convNode->name = conv->name();
  convNode->inputIndex = inputIndex;
  convNode->outputIndex = outputIndex;
  return convNode;
}


void ExportConv::MakeEntry(EXPR *expr) {
  ConvM *conv = static_cast<ConvM *>(expr->node_);
  std::vector<uint32_t> input_idx;
  std::vector<uint32_t> output_idx;
  // create node input
  int input_id = input_list[expr->id()].front();
  uint32_t tensor_id = out_tensors_[input_id];
  input_idx.push_back(tensor_id);
  // create weight tensor
  auto id = meta_graph_->allTensors().size();
  input_idx.push_back(id);
  std::vector<int32_t> dims = {conv->out_channel_,conv->kernel_size_[0], conv->kernel_size[1], conv->in_channel_};
  auto wtensor = CreateTensor(conv->name() + "weights",lite::NodeType_ValueNode, kNumberTypeFloat32, dims,  Convert(conv->weight_.data_));
  output_idx = {id+1};
  // create node
  auto cnode = CreateNode(expr->node_,input_idx,output_idx);
  
  // create out tensor
  std::unique_ptr<schema::TensorT> &in_tensorT = meta_graph_->allTensors.at(tensor_id);
  TensorC in_tensor, weight_tensor;
  TensorT2Tensor(in_tensorT.get(),&in_tensor);
  TensorT2Tensor(wtensor.get(),&weight_tensor);
  flatbuffers::FlatBufferBuilder fbb(kInitialSize);
  auto prim = ConvertToPrimitive(cnode->primitive,&fbb);
  auto op_param = PopulateConvParameter(prim.get());
  fbb.clear();
  TensorC *inputs[] = {&in_tensor, &weight_tensor};
  TensorC output;
  TensorC *outputs[] ={&output};
  Conv2dInferShape(inputs, 2, outputs, 1, op_param);
   std::vector<int32_t> odims
   for (int i=0; i< output->shape_size_; i++) {
     odims.push_back(output->shape_[i]);
   }
  std::vector<uint8_t> dummy_data;
  auto otensor = CreateTensor(std::to_string(id+1),lite::NodeType_CNode,kNumberTypeFloat32,odims, dummy_data );  
  // push all tensors
  parent_->meta_graph->allTensor.emplace_back(std::move(wtensor));
  parent_->meta_graph_->allTensors.emplace_back(std::move(otensor));
  parent_->output_tensors_[expr->id()] = meta_graph->allTensors.size()-1; 
  // add node
  parent->meta_graph_->nodes->emplace_back(cnode);
}
