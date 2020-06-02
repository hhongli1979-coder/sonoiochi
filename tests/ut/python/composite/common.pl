#!/usr/bin/perl

use 5.010;

$cmd = "";

$log1 = "log1";

sub package_ms {
    $package_cmd = "cd ../../../../ && bash build.sh -ed -i -K -j64 &> /dev/null && cd tests/ut/python/composite/";
    system("${package_cmd} > ${log1} 2> /dev/null");
}

sub run_res {
    system("${cmd} > ${log1} 2> /dev/null");
}

sub get_compile_res {
    open LOG1, "<", $log1;
    my $res = "", $total, $emit;
    while(<LOG1>) {
        chomp;
        if (/TotalTime = ([0-9\.]+),/) {
            $total = $1;
        }
        if (/\[task_emit\]: ([0-9\.]+)/) {
            $emit = $1;
        }
    }
    $res = sprintf "%.3f", $total - $emit;
    close LOG1;
    return $res;
}

sub get_res {
    open LOG1, "<", $log1;
    my $res = "";
    while(<LOG1>) {
        chomp;
        if (/per step time: ([0-9\.]+)/) {
            $res = sprintf "%.3f", $1;
        }
    }
    close LOG1;
    return $res;
}

sub perf {
    package_ms();
    my $stage = join("_", @_);
    my $result = "Perf $stage";
    my $compile = "Compile $stage";
    for (my $i = 1; $i < 2; $i++) {
        print "Running ${stage} loop ${i}: ";
        run_res();
        my $res = get_res();
        my $cmpl = get_compile_res();
        if ($res eq "") {
            say "failed!";
            print "storing log: ";
            system("git diff >> ${log1}");
            system("mv -v ${log1} ${log1}.${stage}.${i}");
            $result = "${result} failed!";
            $compile = "${compile} failed!";
            last;
        }
        say "run:${res} compile:${cmpl}";
        $result = "${result} ${res}";
        $compile = "${compile} ${cmpl}";
        print "storing log: ";
        system("git diff >> ${log1}");
        system("mv -v ${log1} ${log1}.${stage}.${i}");
        say;
    }
    say $result;
    say $compile;
}

$rops = "../../../../mindspore/ops/operations/rops.py";
$rgrad_ops = "../../../../mindspore/ops/operations/rgrad_ops.py";

sub reinit {
    system("git checkout ${rops}");
    system("git checkout ${rgrad_ops}");
}

sub apply_op_type {
    $op_name = $_[0]; # for example : ReduceMean
    $op_type = $_[1]; # B or W
    $op_file = $_[2]; # file name which configured `$op_name`
    my $cmd = "sed -i '/^\@ops_selector/N;s/^\@ops_selector\\nclass ${op_name}:/\@ops_selector(\"${op_type}\")\\nclass ${op_name}:/' $op_file";

    if ($op_name eq "Momentum") {
        $cmd = "sed -i '/^\@opt_selector/N;s/^\@opt_selector\\nclass ${op_name}:/\@opt_selector(\"${op_type}\")\\nclass ${op_name}:/' $op_file";
    }
    system($cmd);
    return $op_name;
}

sub MaximumGrad {
    return apply_op_type("MaximumGrad", "W", $rgrad_ops);
}

sub MinimumGrad {
    return apply_op_type("MinimumGrad", "W", $rgrad_ops);
}

sub BiasAddGrad {
    return apply_op_type("BiasAddGrad", "W", $rgrad_ops);
}

sub AbsGrad {
    return apply_op_type("AbsGrad", "W", $rgrad_ops);
}

sub relu {
    MaximumGrad();
    return apply_op_type("ReLU", "W", $rops);
}

sub biasadd {
    return apply_op_type("BiasAdd", "W", $rops);
}

sub bn {
    return apply_op_type("FusedBatchNorm", "W", $rops);
}

sub mean {
    return apply_op_type("ReduceMean", "W", $rops);
}

sub mm {
    return apply_op_type("Momentum", "W", $rops);
}

sub logits {
    return apply_op_type("SoftmaxCrossEntropyWithLogits", "W", $rops);
}

sub logsoftmax {
    return apply_op_type("LogSoftmax", "W", $rops);
}

sub tanh {
    return apply_op_type("Tanh", "W", $rops);
}

sub gelu {
    return apply_op_type("Gelu", "W", $rops);
}

sub layernorm {
    return apply_op_type("LayerNorm", "W", $rops);
}

sub softmax {
    return apply_op_type("Softmax", "W", $rops);
}
