
import os
import argparse
import subprocess

parser = argparse.ArgumentParser(description="Finish test_mobile_lenet.py case")
parser.add_argument("--scheduler_port", type=int, default=8113)

args, _ = parser.parse_known_args()
scheduler_port = args.scheduler_port

cmd = "pid=`ps -ef|grep \"flclient_main_jar\" "
cmd += " |grep -v \"grep\" | grep -v \"finish\" |awk '{print $2}'` && "
cmd += "for id in $pid; do kill -9 $id && echo \"killed $id\"; done"

subprocess.call(['bash', '-c', cmd])