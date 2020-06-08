#!/usr/bin/perl
require "common.pl";

use 5.010;

$cmd = "python test_net.py --do_train=1 --dataset_path=/home/workspace/mindspore_dataset --epoch_size=2";

# single op
reinit();
perf("base");

reinit();
perf(relu());

reinit();
perf(biasadd());

reinit();
perf(bn());

reinit();
perf(mm());

reinit();
perf(mean());

reinit();
perf(logits());

# composite ops
reinit();
perf(relu(), biasadd(), mm(), logits());

reinit();
perf(relu(), biasadd(), mm(), mean(), logits());

reinit();
