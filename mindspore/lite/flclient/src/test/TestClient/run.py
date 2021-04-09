import os
import argparse
import subprocess
import random



parser = argparse.ArgumentParser(description="Run TestClient.java case")
parser.add_argument("--jarPath", type=str, default="../out/artifacts/flclient_main_jar/flclient.main.jar")  # must be absolute path
parser.add_argument("--data_root_path", type=str, default="../src/main/resources/client_data")   # must be absolute path
parser.add_argument("--vocal_file", type=str, default="vocab.txt")   # must be absolute path
parser.add_argument("--label_file", type=str, default="label.tsv")   # must be absolute path
parser.add_argument("--batchSize", type=int, default=16)
parser.add_argument("--flName", type=str, default="albert")
parser.add_argument("--model_path", type=str, default="/ms_file/")    # must be absolute path of .ms files
parser.add_argument("--ip", type=str, default="http://10.113.216.106:")
parser.add_argument("--port", type=int, default=6668)
parser.add_argument("--server_num", type=int, default=0)
parser.add_argument("--worker_num", type=int, default=0)
parser.add_argument("--encryptLevel", type=str, default="NotEncrypt")
parser.add_argument("--earlyStopMod", type=str, default="NotEarlyStop")
parser.add_argument("--use_elb", type=str, default="false")
parser.add_argument("--task", type=str, default="train")


args, _ = parser.parse_known_args()
jarPath = args.jarPath
data_root_path = args.data_root_path
vocal_file = args.vocal_file
label_file = args.label_file
batchSize = str(args.batchSize)
flName = args.flName
model_path = args.model_path
ip = args.ip
port = args.port
server_num = args.server_num
worker_num = args.worker_num
encryptLevel = args.encryptLevel
earlyStopMod = args.earlyStopMod
use_elb = args.use_elb
task = args.task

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
    user = users[i]
    train_path, test_path = "", ""
    if flName == "lenet" :
        train_path, test_path, _, _= get_client_data_path(data_root_path, user)
    else:
        train_path = os.path.join(data_root_path, str(i) + ".tsv") + "," + vocal_file + "," + label_file
        test_path = "null"
    print("===========================")
    print("fl id: ", flId)
    print("train path: ", train_path)
    print("test path: ", test_path)

    cmd_client = "execute_path=$(pwd) && self_path=$(dirname \"${script_self}\") && "
    cmd_client += "rm -rf ${execute_path}/client_" + str(i) + "/ &&"
    cmd_client += "mkdir ${execute_path}/client_" + str(i) + "/ &&"
    cmd_client += "cd ${execute_path}/client_" + str(i) + "/ || exit &&"

    cmd_client += "java -jar "
    cmd_client += jarPath + " "
    cmd_client += train_path + " "
    cmd_client += test_path + " "
    cmd_client += batchSize + " "
    cmd_client += flName + " "
    if flName == "lenet" :
        cmd_client += model_path + "lenet_train.mindir" + str(i) + ".ms" + " "
        print("model path: ", model_path + "lenet_train.mindir" + str(i) + ".ms" + " ")
    else:
        cmd_client += model_path + "albert.mindir" + str(i) + ".ms" + " "
        print("model path: ", model_path + "albert.mindir" + str(i) + ".ms" + " ")
    cmd_client += flId + " "
    cmd_client += ip + " "
    cmd_client += str(port) + " "
    cmd_client += encryptLevel + " "
    cmd_client += earlyStopMod + " "
    cmd_client += use_elb + " "
    cmd_client += str(server_num) + " "
    cmd_client += task + " "
    cmd_client += " > client" + ".log 2>&1 &"
    subprocess.call(['bash', '-c', cmd_client])
