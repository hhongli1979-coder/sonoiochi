bash runtest.sh TCPTest.StartServerFail
bash runtest.sh TCPTest.StartServer2
bash runtest.sh TCPTest.send1Msg
bash runtest.sh TCPTest.sendInvalidMsg
:<<BLOCK
bash runtest.sh TCPTest.sendMsg2
bash runtest.sh TCPTest.send10Msg
BLOCK
