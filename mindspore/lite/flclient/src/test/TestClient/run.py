import os
import argparse
import subprocess
import random



parser = argparse.ArgumentParser(description="Run TestClient.java case")
parser.add_argument("--jarPath", type=str, default="../out/artifacts/flclient_main_jar/flclient.main.jar")  # must be absolute path
parser.add_argument("--data_root_path", type=str, default="../src/main/resources/client_data")   # must be absolute path
parser.add_argument("--flName", type=str, default="lenet")
parser.add_argument("--ip", type=str, default="http://10.113.216.106:")
parser.add_argument("--port", type=int, default=6668)
parser.add_argument("--server_num", type=int, default=0)
parser.add_argument("--worker_num", type=int, default=0)
parser.add_argument("--ifAsync", type=str, default="false")
parser.add_argument("--encryptLevel", type=str, default="NotEncrypt")
parser.add_argument("--use_elb", type=str, default="false")


args, _ = parser.parse_known_args()
jarPath = args.jarPath
data_root_path = args.data_root_path
flName = args.flName
ip = args.ip
port = args.port
server_num = args.server_num
worker_num = args.worker_num
ifAsync = args.ifAsync
encryptLevel = args.encryptLevel
use_elb = args.use_elb

users = ["f0049_32", "f0137_14", "f0141_43", "f0178_39", "f0222_06"]
train_batch_nums = [11, 11, 10, 9, 9]
test_batch_nums = [1, 1, 1, 1, 1]


def generate_port():
    random_port = random.randint(0, 100000) % server_num + port
    return random_port


for i in range(worker_num):
    flId = "f"+str(i)
    num = i % 5
    train_data_name = users[num]+"_train_data.bin"
    train_label_name = users[num]+"_train_label.bin"
    train_data_path = os.path.join(data_root_path, users[num], train_data_name)
    train_label_path = os.path.join(data_root_path, users[num], train_label_name)
    train_path = train_data_path+","+train_label_path
    train_batch_num = str(train_batch_nums[num])

    test_data_name = users[num]+"_test_data.bin"
    test_label_name = users[num]+"_test_label.bin"
    test_data_path = os.path.join(data_root_path, users[num], test_data_name)
    test_label_path = os.path.join(data_root_path, users[num], test_label_name)
    test_path = test_data_path+","+test_label_path
    test_batch_num = str(test_batch_nums[num])

    train_data_size = str(train_batch_nums[num] * 32)

    cmd_client = "execute_path=$(pwd) && self_path=$(dirname \"${script_self}\") && "
    cmd_client += "rm -rf ${execute_path}/client_" + str(i) + "/ &&"
    cmd_client += "mkdir ${execute_path}/client_" + str(i) + "/ &&"
    cmd_client += "cd ${execute_path}/client_" + str(i) + "/ || exit &&"

    cmd_client += "java -jar "
    cmd_client += jarPath + " "
    cmd_client += train_path + " "
    cmd_client += train_batch_num + " "
    cmd_client += test_path + " "
    cmd_client += test_batch_num + " "
    cmd_client += train_data_size+ " "
    cmd_client += flName + " "
    cmd_client += flId + " "
    cmd_client += ip + " "
    cmd_client += str(port) + " "
    cmd_client += ifAsync + " "
    cmd_client += encryptLevel + " "
    cmd_client += use_elb + " "
    cmd_client += str(server_num)
    cmd_client += " > client" + ".log 2>&1 &"
    subprocess.call(['bash', '-c', cmd_client])
