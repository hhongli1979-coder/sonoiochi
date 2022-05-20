package com.mindspore.flclient.actions;

import com.mindspore.flclient.FLClientStatus;
import com.mindspore.flclient.FLLiteClient;
import com.mindspore.flclient.FLParameter;
import com.mindspore.flclient.LocalFLParameter;
import com.mindspore.flclient.common.FLLoggerGenerater;
import com.mindspore.flclient.model.Client;
import com.mindspore.flclient.model.ClientManager;
import com.mindspore.flclient.model.RunType;

import java.util.logging.Logger;

/**
 * description
 * @author       : zhangzhaoju
 * @since  : 2022/5/18
 */
public class FLJobStart extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(FLJobStart.class.toString());
    private static String actionName = FLJobStart.class.toString();

    public FLJobStart(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        return flLiteClient.startFLJob();
    }
}
