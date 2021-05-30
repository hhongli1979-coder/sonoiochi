from tqdm import tqdm
import os
import shutil
import M
from pylab import *
import torch as T

#db_type='emnist'
db_type='jmnist'

traindir = '/opt/share/dataset/EMNIST/training'
valdir = '/opt/share/dataset/EMNIST/testing'
if db_type=='jmnist':
    traindir = '/opt/share/dataset/JMNIST/training'
    valdir = '/opt/share/dataset/JMNIST/testing'

print('loading model...')
m = T.load('binary_untraced.data')

def save_fp32(x, y, target_path):
    # create new directories
    for i in range(e.wayc):
        p = os.path.join(target_path, str(i))
        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)
    # save image
    for i in tqdm(list(range(x.shape[0]))):
        p = os.path.join(target_path, str(y[i].item()))
        nx = x[i].squeeze().numpy()
        nx.tofile(p + f'/x_{i}.fp32')     

print('creating episode...', flush=True)
e = M.Episode(
    backbone = m,
    wayc     = 3,
    shotc    = 3,
    dataset_type = db_type,
)
print('training...', flush=True)
tx, ty     = e.train()
print('testing...', flush=True)
vx, vy, acc = e.test()
print('acc = ',acc, flush=True)

print(f'saving training data to {traindir}', flush=True)
save_fp32(tx, ty, traindir)
print(f'saving validation data to {valdir}', flush=True)
save_fp32(vx, vy, valdir)

print('done!')