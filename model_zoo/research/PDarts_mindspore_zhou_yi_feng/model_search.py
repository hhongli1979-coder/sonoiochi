import numpy as np
import mindspore.nn as nn
from operations import *
from genotypes import PRIMITIVES
from genotypes import Genotype
import mindspore.ops.operations as P
from mindspore import Tensor
import mindspore

serial_num_list=[0]

class MixedOp(nn.Cell):

    def __init__(self, C, stride, switch, p):
        super(MixedOp, self).__init__()
        self.m_ops = nn.CellList()
        self.p = p
        for i in range(len(switch)):
            if switch[i]:
                serial_num=serial_num_list[0]
                primitive = PRIMITIVES[i]
                op = OPS[primitive](C, stride, False)
                if 'pool' in primitive:
                    op = nn.SequentialCell([op, nn.BatchNorm2d(C, affine=False)])
                    op[1].moving_mean.name+='_'+str(serial_num)
                    op[1].moving_variance.name+='_'+str(serial_num)
                    op[1].gamma.name+='_'+str(serial_num)
                    op[1].beta.name+='_'+str(serial_num)
                if isinstance(op, Identity) and p > 0:
                    op=nn.Dropout(1-self.p)
                if isinstance(op, SepConv):
                    op.op[1].weight.name+='_'+str(serial_num)
                    op.op[2].weight.name+='_'+str(serial_num)
                    op.op[3].moving_mean.name+='_'+str(serial_num)
                    op.op[3].moving_variance.name+='_'+str(serial_num)
                    op.op[3].gamma.name+='_'+str(serial_num)
                    op.op[3].beta.name+='_'+str(serial_num)
                    op.op[5].weight.name+='_'+str(serial_num)
                    op.op[6].weight.name+='_'+str(serial_num)
                    op.op[7].moving_mean.name+='_'+str(serial_num)
                    op.op[7].moving_variance.name+='_'+str(serial_num)
                    op.op[7].gamma.name+='_'+str(serial_num)
                    op.op[7].beta.name+='_'+str(serial_num)
                if isinstance(op, DilConv):
                    op.op[1].weight.name+='_'+str(serial_num)
                    op.op[2].weight.name+='_'+str(serial_num)
                    op.op[3].moving_mean.name+='_'+str(serial_num)
                    op.op[3].moving_variance.name+='_'+str(serial_num)
                    op.op[3].gamma.name+='_'+str(serial_num)
                    op.op[3].beta.name+='_'+str(serial_num)
                if isinstance(op, FactorizedReduce):
                    op.conv_1.weight.name+='_'+str(serial_num)
                    op.conv_2.weight.name+='_'+str(serial_num)
                    op.bn.moving_mean.name+='_'+str(serial_num)
                    op.bn.moving_variance.name+='_'+str(serial_num)
                    op.bn.gamma.name+='_'+str(serial_num)
                    op.bn.beta.name+='_'+str(serial_num)
                self.m_ops.append(op)
                serial_num+=1
                serial_num_list[0]=serial_num
                
    def update_p(self):
        for op in self.m_ops:
            if isinstance(op, nn.Dropout):
                op.keep_prob = 1-self.p
                op.dropout = P.Dropout(1-self.p)
                    
    def construct(self, x, weights):
        result=None
        for i in range(len(self.m_ops)):
            w=weights[i]
            op=self.m_ops[i]
            if result is None:
                result=w * op(x)
            else:
                result+= w*op(x)
        return result


class Search_Cell(nn.Cell):

    def __init__(self, steps, multiplier, C_prev_prev, C_prev, C, reduction, reduction_prev, switches, p):
        super(Search_Cell, self).__init__()
        self.reduction = reduction
        self.p = p
        if reduction_prev:
            self.preprocess0 = FactorizedReduce(C_prev_prev, C, affine=False)
            serial_num=serial_num_list[0]
            self.preprocess0.conv_1.weight.name+='_'+str(serial_num)
            self.preprocess0.conv_2.weight.name+='_'+str(serial_num)
            self.preprocess0.bn.moving_mean.name+='_'+str(serial_num)
            self.preprocess0.bn.moving_variance.name+='_'+str(serial_num)
            self.preprocess0.bn.gamma.name+='_'+str(serial_num)
            self.preprocess0.bn.beta.name+='_'+str(serial_num)
            serial_num+=1
            serial_num_list[0]=serial_num
        else:
            self.preprocess0 = ReLUConvBN(C_prev_prev, C, 1, 1, 0, affine=False)
            serial_num=serial_num_list[0]
            self.preprocess0.op[1].weight.name+='_'+str(serial_num)
            self.preprocess0.op[2].moving_mean.name+='_'+str(serial_num)
            self.preprocess0.op[2].moving_variance.name+='_'+str(serial_num)
            self.preprocess0.op[2].gamma.name+='_'+str(serial_num)
            self.preprocess0.op[2].beta.name+='_'+str(serial_num)
            serial_num+=1
            serial_num_list[0]=serial_num
        self.preprocess1 = ReLUConvBN(C_prev, C, 1, 1, 0, affine=False)
        serial_num=serial_num_list[0]
        self.preprocess1.op[1].weight.name+='_'+str(serial_num)
        self.preprocess1.op[2].moving_mean.name+='_'+str(serial_num)
        self.preprocess1.op[2].moving_variance.name+='_'+str(serial_num)
        self.preprocess1.op[2].gamma.name+='_'+str(serial_num)
        self.preprocess1.op[2].beta.name+='_'+str(serial_num)
        serial_num+=1
        serial_num_list[0]=serial_num
        self._steps = steps
        self._multiplier = multiplier
        self.concat=P.Concat(axis=1)

        self.cell_ops = nn.CellList()
        switch_count = 0
        for i in range(self._steps):
            for j in range(2+i):
                stride = 2 if self.reduction and j < 2 else 1
                op = MixedOp(C, stride, switch=switches[switch_count], p=self.p)
                self.cell_ops.append(op)
                switch_count = switch_count + 1
    
    def update_p(self):
        for op in self.cell_ops:
            op.p = self.p
            op.update_p()

    def construct(self, s0, s1, weights):
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        states = [s0, s1]
        offset = 0
        s2=None
        for j in range(len(states)):
            h=states[j]
            if s2 is None:
                s2=self.cell_ops[offset+j](h, weights[offset+j])
            else:
                s2+=self.cell_ops[offset+j](h, weights[offset+j])
        offset += len(states)
        states.append(s2)
        s3=None
        for j in range(len(states)):
            h=states[j]
            if s3 is None:
                s3=self.cell_ops[offset+j](h, weights[offset+j])
            else:
                s3+=self.cell_ops[offset+j](h, weights[offset+j])
        offset += len(states)
        states.append(s3)
        s4=None
        for j in range(len(states)):
            h=states[j]
            if s4 is None:
                s4=self.cell_ops[offset+j](h, weights[offset+j])
            else:
                s4+=self.cell_ops[offset+j](h, weights[offset+j])
        offset += len(states)
        states.append(s4)
        s5=None
        for j in range(len(states)):
            h=states[j]
            if s5 is None:
                s5=self.cell_ops[offset+j](h, weights[offset+j])
            else:
                s5+=self.cell_ops[offset+j](h, weights[offset+j])
        offset += len(states)
        states.append(s5)
        return self.concat((s2,s3,s4,s5))


class Network(nn.Cell):

    def __init__(self, C, num_classes, layers, criterion, steps=4, multiplier=4, stem_multiplier=3, switches_normal=[], switches_reduce=[], p=0.0):
        super(Network, self).__init__()
        self._C = C
        self._num_classes = num_classes
        self._layers = layers
        self._criterion = criterion
        self._steps = steps
        self._multiplier = multiplier
        self.p = p
        self.switches_normal = switches_normal
        switch_ons = []
        for i in range(len(switches_normal)):
            ons = 0
            for j in range(len(switches_normal[i])):
                if switches_normal[i][j]:
                    ons = ons + 1
            switch_ons.append(ons)
            ons = 0
        self.switch_on = switch_ons[0]

        C_curr = stem_multiplier*C
        self.stem = nn.SequentialCell([
            nn.Conv2d(3, C_curr, 3, padding=1, has_bias=False,pad_mode='pad'),
            nn.BatchNorm2d(C_curr)
        ])
    
        C_prev_prev, C_prev, C_curr = C_curr, C_curr, C
        self.cell_list = nn.CellList()
        self.reduction_list=[]
        reduction_prev = False
        for i in range(layers):
            if i in [layers//3, 2*layers//3]:
                C_curr *= 2
                reduction = True
                search_cell = Search_Cell(steps, multiplier, C_prev_prev, C_prev, C_curr, reduction, reduction_prev, switches_reduce, self.p)
            else:
                reduction = False
                search_cell = Search_Cell(steps, multiplier, C_prev_prev, C_prev, C_curr, reduction, reduction_prev, switches_normal, self.p)
#            search_cell = Search_Cell(steps, multiplier, C_prev_prev, C_prev, C_curr, reduction, reduction_prev, switches)
            reduction_prev = reduction
            self.cell_list.append(search_cell)
            self.reduction_list.append(search_cell.reduction)
            C_prev_prev, C_prev = C_prev, multiplier*C_curr
        
        self.softmax_1=nn.Softmax(axis=0)
        self.softmax_2=nn.Softmax(axis=-1)
        self.global_pooling = P.ReduceMean(keep_dims=True)
        self.flatten=nn.Flatten()
        self.classifier = nn.Dense(C_prev, num_classes)
        self._initialize_alphas()

    def construct(self, input):
        s0 = s1 = self.stem(input)
        for i, search_cell in enumerate(self.cell_list):
            reduction=self.reduction_list[i]
            if reduction:
                if self.alphas_reduce.shape[1] == 1:
                    weights = self.softmax_1(self.alphas_reduce)
                else:
                    weights = self.softmax_2(self.alphas_reduce)
            else:
                if self.alphas_normal.shape[1] == 1:
                    weights = self.softmax_1(self.alphas_normal)
                else:
                    weights = self.softmax_2(self.alphas_normal)
            s0, s1 = s1, search_cell(s0, s1, weights)
        out = self.global_pooling(s1,(2,3))
        out=self.flatten(out)
        logits = self.classifier(out)
        return logits

    def update_p(self):
        for search_cell in self.cell_list:
            search_cell.p = self.p
            search_cell.update_p()
    
#    def _loss(self, input, target):
#        logits = self(input)
#        return self._criterion(logits, target) 

    def _initialize_alphas(self):
        k = sum(1 for i in range(self._steps) for n in range(2+i))
        num_ops = self.switch_on
        self.alphas_normal = mindspore.Parameter(Tensor(1e-3*np.random.randn(k, num_ops),dtype=mindspore.float32),name='alphas_normal')
        self.alphas_reduce = mindspore.Parameter(Tensor(1e-3*np.random.randn(k, num_ops),dtype=mindspore.float32),name='alphas_reduce')
        self._arch_parameters = [
            self.alphas_normal,
            self.alphas_reduce,
        ]
    
    def arch_parameters(self):
        return self._arch_parameters


