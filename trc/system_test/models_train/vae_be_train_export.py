import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import saveInOut, TrainWrap

# This file exist only for runp
# In order to run VAE, you need to mask mindir creation in runp and then run it 
# you can use the mindir from HQ - can be found under /opt/share/vae
# or you can create it using docker mindspore/mindspore-gpu:1.2.0-vae
 
M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

batch = 8
# get epoch number
epoch_num = 1
if '-e' in sys.argv:
    i = sys.argv.index('-e')
    epoch_num = int(sys.argv[i+1])
    if (epoch_num < 0):
        print("epoch number must be equal/greater than 0")
        sys.exit(1) 



