#!/bin/bash
python main.py --problem 1 --g_epochs 6000 --f_epochs 6000 --g_lr 0.01 --f_lr 0.01 --use_cuda True --tests_num 10 --g_path "./optimal_state/optimal_state_g_pfnn.ckpt" --f_path "./optimal_state/optimal_state_f_pfnn.ckpt"
