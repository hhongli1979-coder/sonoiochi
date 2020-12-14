import mindspore.nn as nn
import mindspore.ops.operations as P

class ChannelGate(nn.Cell):
    def __init__(self, gate_channel, reduction_ratio=16, num_layers=1):
        super(ChannelGate, self).__init__()
        modules=[]
        modules.append( nn.Flatten() )
        gate_channels = [gate_channel]
        gate_channels += [gate_channel // reduction_ratio] * num_layers
        gate_channels += [gate_channel]
        for i in range( len(gate_channels) - 2 ):
            modules.append( nn.Dense(gate_channels[i], gate_channels[i+1]) )
            modules.append(  nn.BatchNorm1d(gate_channels[i+1]) )
            modules.append(  nn.ReLU() )
        modules.append(  nn.Dense(gate_channels[-2], gate_channels[-1]) )
        
        self.gate_c=nn.SequentialCell(modules)
        self.global_avg_pool = P.ReduceMean(keep_dims=True)
        self.expand_dims=P.ExpandDims()
        
    def construct(self, in_tensor):
        global_avg_pool = self.global_avg_pool( in_tensor,(2,3))
        result=self.gate_c( global_avg_pool )
        result=self.expand_dims(result,2)
        result=self.expand_dims(result,3)
        return P.BroadcastTo(in_tensor.shape)(result)

class SpatialGate(nn.Cell):
    def __init__(self, gate_channel, reduction_ratio=16, dilation_conv_num=2, dilation_val=4):
        super(SpatialGate, self).__init__()
        modules=[]
        modules.append( nn.Conv2d(gate_channel, gate_channel//reduction_ratio, kernel_size=1,has_bias=True,pad_mode='pad'))
        modules.append( nn.BatchNorm2d(gate_channel//reduction_ratio) )
        modules.append(nn.ReLU() )
        for i in range( dilation_conv_num ):
            modules.append(  nn.Conv2d(gate_channel//reduction_ratio, gate_channel//reduction_ratio, kernel_size=3, \
						padding=dilation_val, dilation=dilation_val,has_bias=True,pad_mode='pad') )
            modules.append( nn.BatchNorm2d(gate_channel//reduction_ratio) )
            modules.append(  nn.ReLU() )
        modules.append( nn.Conv2d(gate_channel//reduction_ratio, 1, kernel_size=1,has_bias=True,pad_mode='pad') )
        self.gate_s = nn.SequentialCell(modules)
        
    def construct(self, in_tensor):
        result=self.gate_s( in_tensor )
        return P.BroadcastTo(in_tensor.shape)(result)
    
class BAM(nn.Cell):
    def __init__(self, gate_channel):
        super(BAM, self).__init__()
        self.channel_att = ChannelGate(gate_channel)
        self.spatial_att = SpatialGate(gate_channel)
        self.sigmoid=nn.Sigmoid()
        
    def construct(self,in_tensor):
        att = 1 + self.sigmoid( self.channel_att(in_tensor) * self.spatial_att(in_tensor) )
        return att * in_tensor
