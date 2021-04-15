#!/bin/bash
python train_imagenet.py \
            --hymenoptera_path "./hymenoptera_data/" \
            --epochs 5 \
            --lr 0.01 \
            --class_num 2