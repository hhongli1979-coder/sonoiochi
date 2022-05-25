package com.mindspore.flclient.actions;

import com.mindspore.flclient.FLClientStatus;
import com.mindspore.flclient.FLLiteClient;
import com.mindspore.flclient.FLParameter;
import com.mindspore.flclient.LocalFLParameter;
import com.mindspore.flclient.common.FLLoggerGenerater;

import java.util.logging.Logger;

/**
 * description
 *
 * @author : zhangzhaoju
 * @since : 2022/5/18
 */
public class FLLocalTrainer extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(FLLocalTrainer.class.toString());
    private static String actionName = FLLocalTrainer.class.toString();

    public FLLocalTrainer(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        return flLiteClient.trainLoop();
    }
}
