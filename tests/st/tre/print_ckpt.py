#!/usr/bin/env python

import sys
import numpy as np
import mindspore as ms

if len(sys.argv) < 2:
    print(f'Usage: {sys.argv[0]} ckpt_file')
    sys.exit()

ckpt_file = sys.argv[1]

file_fmt = ckpt_file[ckpt_file.rfind('.') + 1 : ]

param_dict = ms.load_checkpoint(ckpt_file, format=file_fmt)
for name, param in param_dict.items():
    print(name, param.asnumpy())
    # print(name, np.linalg.norm(param.asnumpy()))

