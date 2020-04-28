from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops import functional as F
from mindspore.ops import composite as C
import numpy as np
import mindspore.nn as nn
from mindspore.common.parameter import Parameter
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor
import mindspore.common.dtype as mstype

class CRF(nn.Cell):
    """
    target_size: The number of NER target(without START, END)

    """
    def __init__(self, tag_to_index, batch_size=1, seq_length=128, is_training=True ):

        super(CRF, self).__init__()
        self.target_size = len(tag_to_index)
        self.is_training = is_training
        self.tag_to_index = tag_to_index
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.rows = Tensor([i for i in range(batch_size)], mstype.int32)  # Tensor 0 1 2 3 4 5
        self.START_TAG = "<START>"
        self.STOP_TAG =  "<STOP>"
        self.START_VALUE = Tensor(self.target_size-2, dtype=mstype.int32)
        self.STOP_VALUE = Tensor(self.target_size-1, dtype=mstype.int32)
        transitions = np.random.normal(size=(self.target_size, self.target_size)).astype(np.float32)
        transitions[tag_to_index[self.START_TAG], :] = -10000
        transitions[:, tag_to_index[self.STOP_TAG]] = -10000
        self.transitions = Parameter(Tensor(transitions), name="transition_matrix")
        self.cat = P.Concat(axis=-1)
        self.unpack = P.Unpack(axis=1)  #1024,35---->(1,35)*1024
        self.argmax = P.ArgMaxWithValue(axis=-1)
        self.log = P.Log()
        self.exp = P.Exp()
        self.sum = P.ReduceSum()
        self.reshape = P.Reshape()
        self.expand = P.ExpandDims()
        self.tile = P.Tile()
        self.mean = P.ReduceMean()
        self.shape = P.Shape()
        self.scores = Tensor(np.zeros((self.batch_size)), dtype=mstype.float32)
        init_alphas = np.ones(shape=(self.batch_size, self.target_size)) * -10000.0
        #init_alphas = np.ones(shape=(1, self.target_size)) * -10000.0
        init_alphas[:,self.tag_to_index[self.START_TAG]] = 0.
        self.init_alphas = Tensor(init_alphas, dtype=mstype.float32)
        self.pack = P.Pack(axis=1)
        self.gathernd = P.GatherNd()
        self.cast = P.Cast() 
        self.reduce_max = P.ReduceMax()
        self.STOP_VALUE_LIST = Tensor([self.target_size-1]*self.batch_size, mstype.int32)
        self.transpose = P.Transpose()

    def log_sum_exp(self, logits):
        #index, max_score = self.argmax(self.reshape(logtis, (-1,)))
        max_score = self.reduce_max(logits, -1)  #16 5 5
        #max_score = self.reshape(max_score, (self.batch_size, -1)) #[16]
        #max_score_broadcast = self.tile(max_score, (1, self.target_size ))   #broadcast  need to check
        #max_score_broadcast = self.reshape(max_score_broadcast, (self.batch_size, self.target_size, -1))   #to be deleted
        #max_score_broadcast = self.transpose(max_score_broadcast, (0,2,1))
        #max_score_broadcast = self.expand(max_score, -1) #16 5 1
        #index, max_score = self.argmax(logits)
        max_score_broadcast = self.expand(max_score, -1) 
        #score = self.log(self.sum(self.exp(logits - max_score_broadcast), -1))
        score = self.log(self.sum(self.exp(logits - max_score_broadcast), -1))
        score = max_score + score
        return score

    def log_sum_exp_scalar(self, logits):
        #index, max_score = self.argmax(self.reshape(logtis, (-1,)))
        max_score = self.reduce_max(logits, 1)
        max_score = self.reshape(max_score, (self.batch_size, -1)) #[16]
        #max_score_broadcast = self.tile(max_score, (self.target_size, ))   #broadcast  need to check
        #max_score_broadcast = self.reshape(max_score_broadcast, (self.batch_size, -1))   #to be deleted
        #score = self.log(self.sum(self.exp(logits - max_score_broadcast), 1))
        score = self.log(self.sum(self.exp(logits - max_score), 1))
        score = max_score + score
        return score

    def _score_sentence(self, features, label):
    #def _score_sentence(self, features):
        """
        features:16,11,5
        label:16,11
        """
        label = label * 1
        #label = self.label
        batch_size, seq_length = self.shape(label)
        #batch_size, seq_length = (32, 128)
        concat_A = self.tile(self.reshape(self.START_VALUE, (1, )), (batch_size,))
        concat_A = self.reshape(concat_A, (batch_size, 1))
        labels = self.cat((concat_A, label))  #label(16,128)     (16,1)
        #feats = self.unpack(features)  #(1,35)*1024  tuple
        score = self.scores
        i = 0
        for idx in range(self.seq_length):
        #for feat in feats:  #feat  16,5
            feat = features[:,idx,:]
            index = self.pack((labels[:,i + 1], labels[:,i]))  # 16,2
            index_feat = self.pack((self.rows, labels[:,i+1]))
            score = score + self.gathernd(self.transitions, index) + self.gathernd(feat, index_feat)
            i = i + 1
        index = self.pack((self.tile(self.STOP_VALUE, (self.batch_size,)), labels[:,seq_length-1]))
        #index = self.pack((self.STOP_VALUE_LIST, labels[:,seq_length-1]))
        score = score + self.gathernd(self.transitions, index)
        score = self.reshape(score, (self.batch_size, -1))
        return score

    def _forward_alg(self, features):
        """
        features 16,11,5
        """
        forward_var = self.init_alphas #16,5
        #feats = self.unpack(features)  # (16,5)*11
        for idx in range(self.seq_length):
        #for feat in feats: #feat 16,5
            feat = features[:,idx,:]
            emit_score = self.reshape(feat, (self.batch_size, self.target_size, 1))  #16,5,1
            #next_tag_var = self.expand(forward_var,2) + self.transitions + emit_score #16 5 5
            next_tag_var = self.transitions + emit_score + self.expand(forward_var, 1)#16 5 5
            alphas_tc = self.log_sum_exp(next_tag_var)  
            forward_var = self.reshape(alphas_tc, (self.batch_size, -1)) 
            #forward_var = feat

        terminal_var = forward_var + self.reshape(self.transitions[self.target_size-1, :], (1, -1))
        alpha = self.log_sum_exp(terminal_var)
        alpha = self.reshape(alpha, (self.batch_size, -1))
        return alpha
        #return feats[0]

    def _viterbi_decode(self, features):
        """
        features 16,11,5
        """
        backpointers = ()
        forward_var = self.init_alphas #16,5
        #feats = self.unpack(features)
        #for feat in feats: #feat 16,5
        for idx in range(self.seq_length):
            feat = features[:,idx,:]
            bptrs_t = ()  # holds the backpointers for this step
            #viterbivars_t = ()  # holds the viterbi variables for this step
            #for next_tag in range(self.target_size):
            #    next_tag_var = forward_var + self.reshape(self.transitions[next_tag, :], (1, -1))  # 16,5
            #    best_tag_id, _ = self.argmax(next_tag_var)  #[16]
            #    bptrs_t += (best_tag_id, )  # ( [],[],[],[])  ([4],[4],[4],[4])
            #    index = self.pack((self.rows, best_tag_id))
            #    viterbivars_t += (self.gathernd(next_tag_var, index), )
            #forward_var = self.reshape(self.pack(viterbivars_t), (self.batch_size, -1)) + feat
            next_tag_var = self.expand(forward_var, 1) + self.transitions   # 16,5,5
            best_tag_id, best_tag_value = self.argmax(next_tag_var)         # 16,5
            bptrs_t += (best_tag_id, )    #( ([16,5]), ([16,5]),([16,5]),([16,5]))
            forward_var = best_tag_value + feat

            backpointers += (bptrs_t, )  # (( [],[],[],[]),( [],[],[],[]),( [],[],[],[])....)    (([4],[4],[4],[4]),([4],[4],[4],[4]),([4],[4],[4],[4])....) 
        terminal_var = forward_var + self.reshape(self.transitions[self.target_size-1, :], (1, -1))  # 其他标签到STOP_TAG的转移概率
        best_tag_id, _ = self.argmax(terminal_var)
        index = self.pack((self.rows, best_tag_id))
        path_score = self.gathernd(terminal_var, index)
        
        return backpointers, best_tag_id, path_score

    def construct(self, features, label):
        """

        :param features: 16*128, 35
        :param label: 16,128
        :param is_training:
        :return:
        """
        if(self.is_training):
            forward_score = self._forward_alg(features)
            gold_score = self._score_sentence(features, label)
            #gold_score = self._score_sentence(features)
            return self.mean(forward_score - gold_score)
            #return self.mean(gold_score)
            #loss = gold_score
            #return self.cast(loss, mstype.float32)
            #return forward_score
        else:
            path_list, tag, best_path_score  = self._viterbi_decode(features)
            return path_list, tag, best_path_score 



def postprocess(backpointers, best_tag_id):
    """
    best_tag_id []  [4]
    backpointers # (( [],[],[],[]),( [],[],[],[]),( [],[],[],[])....)    (([4],[4],[4],[4]),([4],[4],[4],[4]),([4],[4],[4],[4])....) 
    """
    best_tag_id = best_tag_id.asnumpy()
    batch_size = len(best_tag_id)
    best_path = []
    for i in range(batch_size):
        best_path.append([])
        best_local_id = best_tag_id[i]
        best_path[-1].append(best_local_id)
        for bptrs_t in reversed(backpointers):#从后向前走，找到一个best路径
            bptrs_t = bptrs_t[0].asnumpy()
            local_idx = bptrs_t[i]
            best_local_id = local_idx[best_local_id]
            best_path[-1].append(best_local_id)
            # Pop off the start tag (we dont want to return that to the caller)
        start = best_path[-1].pop()
        best_path[-1].reverse()# 把从后向前的路径正过来
    return best_path

def postprocess_origin(backpointers, best_tag_id):

    best_tag_id = best_tag_id.asnumpy()
    best_path = [int(best_tag_id)]
    for bptrs_t in reversed(backpointers):#从后向前走，找到一个best路径
        best_tag_id = bptrs_t[best_tag_id]
        best_tag_id = best_tag_id.asnumpy()
        best_path.append(int(best_tag_id))
            # Pop off the start tag (we dont want to return that to the caller)
    start = best_path.pop()
    best_path.reverse()# 把从后向前的路径正过来
    return best_path

class trainonestep(nn.Cell):
    def __init__(self, network, optimizer, sens=1.0):
        super(trainonestep, self).__init__()
        self.network = network
        self.weights = ParameterTuple(network.trainable_params())
        self.optimizer = optimizer
        self.grad = C.GradOperation('grad', get_by_list=True, sens_param=True)
        self.sens = sens
        self.cast = P.Cast()

    def construct(self, feats, label):
        weights = self.weights
        loss = self.network(feats, label)
        sens = P.Fill()(P.DType()(loss), P.Shape()(loss), self.sens)
        grads = self.grad(self.network, weights)(feats, label, sens)
        succ = self.optimizer(grads)
        F.depend(loss, succ)
        #return F.depend(loss, succ)
        return loss, grads
