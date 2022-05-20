package com.mindspore.flclient.actions;

import com.mindspore.flclient.*;
import com.mindspore.flclient.common.FLLoggerGenerater;
import com.mindspore.flclient.model.Client;
import com.mindspore.flclient.model.ClientManager;
import com.mindspore.flclient.model.RunType;
import mindspore.schema.ResponseCode;

import java.util.logging.Logger;

/**
 * description Do Input Setter
 * @author       : zhangzhaoju
 * @since  : 2022/5/18
 */
public class InputSetter extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(InputSetter.class.toString());
    private static String actionName = InputSetter.class.toString();

    public InputSetter(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        Client client = ClientManager.getClient(flParameter.getFlName());
        if (client == null) {
            LOGGER.severe("Can't find Client for model " + flParameter.getFlName() +
                    ", Please register first. More info refer to:" +
                    "https://www.mindspore.cn/federated/docs/en/r1.7/deploy_federated_client.html#building-a-package ");
            return FLClientStatus.FAILED;
        }
        int dataSize = client.initDataSets(flParameter.getDataMap()).get(RunType.TRAINMODE);
        if (dataSize <= 0) {
            LOGGER.severe("Do initDataSets failure. Get dataSize " + dataSize);
            return FLClientStatus.FAILED;
        }
        flLiteClient.setTrainDataSize(dataSize);
        return FLClientStatus.SUCCESS;
    }
}
