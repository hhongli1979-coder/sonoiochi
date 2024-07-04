import threading
import socket
import time
import json
from mindspore import log as logger
from mindspore.recovery_server import SocketListenerThread, ServerConfig


class CommunicateWithBThread(threading.Thread):
    def __init__(self, target_host, target_port):
        super().__init__()
        self.target_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.target_sock.connect((target_host, target_port))
        self.lock = threading.Lock()

    def send_signal(self, signal):
        """send signal"""
        with self.lock:
            self.target_sock.sendall(signal.encode())

    def receive_signal(self):
        """receive"""
        return self.target_sock.recv(1024).decode()

    def run(self):
        try:
            time.sleep(3)
            logger.warning("start send msg to mindspore")
            msg = {"type": ServerConfig.START_D2H,
                   "msg": "start d2h",
                   "status": True}
            self.send_signal(json.dumps(msg))

            while True:
                # wait receive
                logger.warning("wait receive meg...")
                response = self.receive_signal()
                logger.warning(f"response from mindspore:{response} ")
                dic = json.loads(str(json.loads(response)))
                job_type = dic.get("type", "")

                if job_type == ServerConfig.D2H_DONE:
                    logger.warning("\nreceived d2h_done from mindspore start recovery...")
                    for _ in range(10):
                        logger.warning("Simulated recovery...")
                        time.sleep(1)
                    logger.warning("recovery success")
                    time.sleep(1)
                    msg = {"type": ServerConfig.RECOVERY_DONE,
                           "msg": "start reload ckpt",
                           "status": True}
                    self.send_signal(json.dumps(msg))
                if job_type == ServerConfig.RESET_DONE:
                    logger.warning(f"----done")
                    break

        except Exception as e:
            logger.warning(f"error: {e}")
        finally:
            self.target_sock.close()


if __name__ == "__main__":
    try:
        communicate_thread = CommunicateWithBThread(ServerConfig.HOST_PORT["HOST"], ServerConfig.HOST_PORT["PORT"])
        communicate_thread.start()
        communicate_thread.join()  # wait for thread to finish
    except Exception as e:
        logger.warning(f"exception {e}, check ip, port, or verify whether the server has already been started!")
