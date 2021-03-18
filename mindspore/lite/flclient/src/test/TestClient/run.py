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

# users = ["f0049_32", "f0137_14", "f0141_43", "f0178_39", "f0222_06"]
# train_batch_nums = [11, 11, 10, 9, 9]
# test_batch_nums = [1, 1, 1, 1, 1]
users = os.listdir(data_root_path)
def get_client_data_path(data_root_path, user):
    use_path = os.path.join(data_root_path, user)
    bin_file_paths = os.listdir(use_path)

    train_data_path = ""
    train_label_path = ""
    train_batch_num = ""

    test_data_path = ""
    test_label_path = ""
    test_batch_num = ""

    for file in bin_file_paths:
        info = file.split(".")[0].split("_")
        if info[4] == "train" and info[5] == "data":
            train_data_path = os.path.join(use_path, file)
            train_batch_num = info[3]
        elif info[4] == "train" and info[5] == "label":
            train_label_path = os.path.join(use_path, file)
        elif info[4] == "test" and info[5] == "data":
            test_data_path = os.path.join(use_path, file)
            test_batch_num = info[3]
        elif info[4] == "test" and info[5] == "label":
            test_label_path = os.path.join(use_path, file)
    train_path = train_data_path + "," + train_label_path
    test_path = test_data_path + "," + test_label_path

    return train_path, test_path, train_batch_num, test_batch_num


for i in range(worker_num):
    flId = "f"+str(i)
    num = i % 5
    user = users[num]
    train_path, test_path, train_batch_num, test_batch_num = get_client_data_path(data_root_path, user)

    train_data_size = str(int(train_batch_num) * 32)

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
