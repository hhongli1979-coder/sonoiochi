# mini-yolo
loss-layer 


| Case | loss_name         | error   |
|:-------|------------------|---------|
|No BN | StridedSlice-op308|0.300105%|
|No LR | StridedSlice-op308 |

#Fix image layout!

| Case     | loss_name         | error   |
|:---------|-------------------|---------|
|No BN LR=0 | StridedSlice-op308    |0%       |
|No BN LR=0.001 | StridedSlice-op308 | 0%
|BN LR=0.001 | StridedSlice-op345 | 20% |
|BN LR=0     | StridedSlice-op345 | 0 % |
|conv0 BN LR=0.001| StridedSlice-op325 | 0.02%|
|conv0+1 BN LR=0.001| StridedSlice-op343 | 1.5% |
