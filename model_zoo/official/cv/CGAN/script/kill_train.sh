#!/bin/sh
ps -ef|grep root|grep python|grep train_with_ckpt.py |awk '{print $2}'|xargs kill -9