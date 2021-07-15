
import os
import sys
import numpy as np
import copy
import mindspore as M
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype
from mindspore.train.serialization import export

sys.path.append('../utils')

model_zoo_path = os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path)
sys.path.append(model_zoo_path+'/official/nlp/tinybert')

from train_utils import saveInOut, TrainWrap, saveT, setupBertGradPrint
from official.nlp.tinybert.src.model_utils.config import config as args_opt, common_cfg, bert_teacher_net_cfg, bert_student_net_cfg
from official.nlp.tinybert.src.tinybert_model import TinyBertModel

class BertNetworkWithLoss_gd(M.nn.Cell):
    """
    Provide bert pre-training loss through network.
    Args:
        config (BertConfig): The config of BertModel.
        is_training (bool): Specifies whether to use the training mode.
        use_one_hot_embeddings (bool): Specifies whether to use one-hot for embeddings. Default: False.
    Returns:
        Tensor, the loss of the network.
    """

    def __init__(self, student_config, is_training, use_one_hot_embeddings=False,
                 is_att_fit=False, is_rep_fit=True):
        super(BertNetworkWithLoss_gd, self).__init__()
        # load teacher model
        self.bert = TinyBertModel(
            student_config, is_training, use_one_hot_embeddings)
        self.cast = P.Cast()
        self.fit_dense = M.nn.Dense(student_config.hidden_size,
                                    student_config.hidden_size).to_float(student_config.compute_type)
        self.student_layers_num = student_config.num_hidden_layers
        self.is_att_fit = is_att_fit
        self.is_rep_fit = is_rep_fit
        self.loss_mse = M.nn.MSELoss()
        self.select = P.Select()
        self.zeroslike = P.ZerosLike()
        self.dtype = student_config.dtype

    def construct(self,
                  input_ids,
                  input_mask,
                  token_type_id,
                  label):
        """general distill network with loss"""
        # student model
        _, _, _, student_seq_output, student_att_output = self.bert(
            input_ids, token_type_id, input_mask)
        total_loss = 0
        if self.is_att_fit:
            selected_student_att_output = ()
            for i in range(self.student_layers_num):
                selected_student_att_output += (student_att_output[i],)
            att_loss = 0
            for i in range(self.student_layers_num):
                student_att = selected_student_att_output[i]
                student_att = self.select(student_att <= self.cast(-100.0, mstype.float32), self.zeroslike(student_att),
                                          student_att)
                att_loss += self.loss_mse(student_att, label)
            total_loss += att_loss
        if self.is_rep_fit:
            selected_student_seq_output = ()
            fit_dense_out = self.fit_dense(student_seq_output[0])
            fit_dense_out = self.cast(fit_dense_out, self.dtype)
            selected_student_seq_output += (fit_dense_out,)
            rep_loss = 0
            student_rep = selected_student_seq_output[0]
            rep_loss += self.loss_mse(student_rep, label)
            total_loss += rep_loss
        return self.cast(total_loss, mstype.float32)


class BertTrainCell(M.nn.Cell):
    """
    Encapsulation class of bert network training.

    Append an optimizer to the training network after that the construct
    function can be called to create the backward graph.

    Args:
        network (Cell): The training network. Note that loss function should have been added.
        optimizer (Optimizer): Optimizer for updating the weights.
        sens (Number): The adjust parameter. Default: 1.0.
    """

    def __init__(self, network, optimizer, sens=1.0):
        super(BertTrainCell, self).__init__(auto_prefix=False)
        self.network = network
        self.network.set_grad()
        self.weights = optimizer.parameters
        self.optimizer = optimizer
        self.sens = sens
        self.grad = C.GradOperation(get_by_list=True,
                                    sens_param=True)
        self.reducer_flag = False
        self.grad_reducer = F.identity
        self.degree = 1
        self.cast = P.Cast()
        self.hyper_map = C.HyperMap()

    def construct(self,
                  input_ids,
                  input_mask,
                  token_type_id, label):
        """Defines the computation performed."""
        weights = self.weights
        loss = self.network(input_ids,
                            input_mask,
                            token_type_id, label)
        grads = self.grad(self.network, weights)(input_ids,
                                                 input_mask,
                                                 token_type_id,
                                                 label,self.cast(F.tuple_to_array((self.sens,)),
                                                           mstype.float32))
                                                
        # apply grad reducer on grads
        grads = self.grad_reducer(grads)
        succ = self.optimizer(grads)
        return F.depend(loss, succ)

def printTuple(output, next=[],level=0, offset=0):
    if isinstance(output, tuple):
        for id,x in  enumerate(output):
            if isinstance(x,tuple):
                next.append((id,x))
                print('tupple l={} id={}'.format(level,id))
            else:
               if isinstance(x,M.Tensor):
                    print('shape={}, l={}, id={}'.format(x.shape,level,id+offset))
               else:
                    print('value={}, l={}, id={}'.format(x,level,id+offset))
    else:
        print('shape={}, l={} id={}'.format(output.shape,level,0))
    for id,x in next:
        printTuple(x,[],level+1,id)



M.context.set_context(mode=M.context.PYNATIVE_MODE,
                      device_target="CPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

# x=M.Tensor(np.ones((32,3,224,224)), M.float32)
input_ids = np.abs(np.random.randn(32, 128)*2)
input_ids = np.clip(input_ids,0,1)
input_ids = M.Tensor(input_ids,M.int32)
token_type_id = M.Tensor(np.zeros((32, 128), np.int32))
input_mask = M.Tensor(np.zeros((32, 128), np.int32))
label = M.Tensor(np.zeros((4096, 384), np.int32))

#input_ids = M.Tensor(np.fromfile("../train_io/tinybert_input2.bin",dtype=np.int32),M.int32)


bert_student_net_cfg.hidden_dropout_prob = 0.0
bert_student_net_cfg.attention_probs_dropout_prob = 0.0
bert_student_net_cfg.compute_type=mstype.float32

#==============Training===============
nloss = BertNetworkWithLoss_gd(
bert_student_net_cfg, is_training=True, use_one_hot_embeddings=False)
optimizer = M.nn.Adam(nloss.bert.trainable_params(), learning_rate=1e-3, beta1=0.5, beta2=0.7,
                      eps=1e-2, use_locking=True, use_nesterov=False, weight_decay=0.1, loss_scale=0.3)
net = BertTrainCell(nloss, optimizer)
net.set_train(True)
export(net, input_ids, token_type_id, input_mask, label,
       file_name="tinybert_train", file_format='MINDIR')
y = net(input_ids, token_type_id, input_mask, label)
net.set_train(False)
out = net.network.bert(input_ids, token_type_id, input_mask)
printTuple(out)
y=out[3]
print('y[0]=',y[0].shape,y[0].dtype)

#export(net, input_ids, token_type_id, input_mask, label,
#       file_name="tinybert_train", file_format='MINDIR')

saveT(input_ids, '../train_io/tinybert_input1.bin')
saveT(token_type_id, '../train_io/tinybert_input2.bin')
saveT(input_mask, '../train_io/tinybert_input4.bin')
saveT(label, '../train_io/tinybert_input3.bin')
saveT(y[0],  '../train_io/tinybert_output1.bin')
saveT(net.network.bert.tinybert_embedding_postprocessor.layernorm.gamma,"gamma.bin")



# word_embeddings = net.network.bert.tinybert_embedding_lookup(input_ids)
# embedding_output = net.network.bert.tinybert_embedding_postprocessor(token_type_id, word_embeddings)
# word_embeddings = net.network.bert.tinybert_embedding_lookup(input_ids)
# token_type_embeddings = net.network.bert.tinybert_embedding_postprocessor.token_type_embedding(token_type_id)
# input=net.network.bert.tinybert_embedding_postprocessor.add(word_embeddings, token_type_embeddings)
# position_embeddings = net.network.bert.tinybert_embedding_postprocessor.full_position_embedding(net.network.bert.tinybert_embedding_postprocessor.position_ids)
# input=net.network.bert.tinybert_embedding_postprocessor.add(input, position_embeddings)
# print('input checksum=',input.asnumpy().flatten().sum())
# print(net.network.bert.tinybert_embedding_postprocessor.use_token_type)
# print(net.network.bert.tinybert_embedding_postprocessor.use_relative_positions)  
# print (embedding_output.shape, embedding_output.asnumpy().flatten().sum())
# print('hidden size={}'.format(bert_student_net_cfg.hidden_size))
# layer_norm=M.nn.LayerNorm((bert_student_net_cfg.hidden_size,))
# out=layer_norm(input)
# saveT(out,"out.bin")
# print('out checksum=',out.asnumpy().flatten().sum())
# mean = input.asnumpy().mean(axis=2)
# var = input.asnumpy().var(axis=2)
# deno = 1.0/(np.sqrt(var + 1e-7))
# print(mean.shape)
# print(var.shape)
# print('mean=',mean.flatten()[0:100])
# print('var=', var.flatten()[0:100])
# print('deno=',deno.flatten()[0:100])
#weight = net.network.bert.tinybert_encoder.layers[0].attention.attention.query_layer.weight
#print('weight sum={}'.format(weight.sum()))

#saveInOut("../train_io/tiny_bert", x, label, net, epoch=epoch_num)
#====================Inference Only=====================================
""" net=TinyBertModel(bert_student_net_cfg, False, use_one_hot_embeddings=False)
out = net(input_ids, token_type_id, input_mask)
printTuple(out,[],0)
print('out[1]=',out[1].shape,out[1].dtype)

#export(net, input_ids, token_type_id, input_mask, label,
#       file_name="tinybert_train", file_format='MINDIR')

export(net, input_ids, token_type_id, input_mask,
       file_name="tinybert_train", file_format='MINDIR')

saveT(input_ids, '../train_io/tinybert_input2.bin')
saveT(token_type_id, '../train_io/tinybert_input1.bin')
saveT(input_mask, '../train_io/tinybert_input3.bin')
saveT(out[1],  '../train_io/tinybert_output1.bin')
saveT(out[0],  '../train_io/tinybert_output2.bin') """