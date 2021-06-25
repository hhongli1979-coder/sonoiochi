import mindspore.ops as ops


def _gather_feat(feat, ind, mask=None):
    dim=feat.shape[2]
    expand_dims = ops.ExpandDims()
    ind=expand_dims(ind,2)
    shape=(ind.shape[0], ind.shape[1],dim)
    broadcast_to = ops.BroadcastTo(shape)
    ind = broadcast_to(ind)
    feat = ops.GatherD()(feat, 1,ind)
    if mask is not None:
        mask = expand_dims(mask, 2)
        broadcast = ops.BroadcastTo(feat.shape)
        mask=broadcast_to(mask)
        # feat = feat[mask]
        # feat = feat.view(-1, dim)
    return feat

def _tranpose_and_gather_feat(feat, ind):
    transpose = ops.Transpose()
    feat = transpose(feat, (0, 2, 3, 1))
    feat = feat.view(feat.shape[0], -1, feat.shape[3])
    feat = _gather_feat(feat, ind)
    return feat
