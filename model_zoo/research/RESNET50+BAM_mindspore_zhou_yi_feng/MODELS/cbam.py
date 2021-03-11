import mindspore.nn as nn
import mindspore.ops.operations as P

class BasicConv(nn.Cell):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, has_bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, group=groups, has_bias=has_bias,pad_mode='pad')
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def construct(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class ChannelGate(nn.Cell):
    def __init__(self, gate_channels, reduction_ratio=16, pool_types=['avg', 'max']):
        super(ChannelGate, self).__init__()
        self.pool_types = pool_types
        for pool_type in self.pool_types:
            if pool_type=='avg':
                self.global_avg_pool = P.ReduceMean(keep_dims=True)
            elif pool_type=='max':
                self.global_max_pool = P.ReduceMax(keep_dims=True)
        self.gate_channels = gate_channels
        self.mlp = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Dense(gate_channels // reduction_ratio, gate_channels)
            ])
        self.sigmoid=nn.Sigmoid()
        self.expand_dims=P.ExpandDims()
        
    def construct(self, x):
        channel_att_sum = None
        type_lens=len(self.pool_types)
        for i in range(type_lens):
            pool_type=self.pool_types[i]
            if pool_type=='avg':
                global_avg_pool = self.global_avg_pool(x,(2,3))
                channel_att_raw = self.mlp( global_avg_pool )
            else:
                global_max_pool = self.global_max_pool(x,(2,3))
                channel_att_raw = self.mlp( global_max_pool )

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = self.sigmoid(channel_att_sum)
        scale=self.expand_dims(scale,2)
        scale=P.BroadcastTo(x.shape[0:3])(scale)
        scale=self.expand_dims(scale,3)
        scale=P.BroadcastTo(x.shape)(scale)
        return x * scale

class ChannelPool(nn.Cell):
    def __init__(self):
        super(ChannelPool, self).__init__()
        self.concat=P.Concat(axis=1)
        self.max=P.ReduceMax(keep_dims=True)
        self.mean=P.ReduceMean(keep_dims=True)
    
    def construct(self, x):
        return self.concat( (self.max(x,1), self.mean(x,1)) )

class SpatialGate(nn.Cell):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2, relu=False)
        self.sigmoid=nn.Sigmoid()
    def construct(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = self.sigmoid(x_out) # broadcasting
        return x * scale

class CBAM(nn.Cell):
    def __init__(self,gate_channels, reduction_ratio=16, pool_types=['avg', 'max'], no_spatial=False):
        super(CBAM, self).__init__()
        self.ChannelGate = ChannelGate(gate_channels, reduction_ratio, pool_types)
        self.no_spatial=no_spatial
        if not no_spatial:
            self.SpatialGate = SpatialGate()
    def construct(self, x):
        x_out = self.ChannelGate(x)
        if not self.no_spatial:
            x_out = self.SpatialGate(x_out)
        return x_out
