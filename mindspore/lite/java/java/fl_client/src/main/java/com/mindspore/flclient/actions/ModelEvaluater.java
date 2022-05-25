package com.mindspore.flclient.actions;

import com.mindspore.flclient.FLClientStatus;
import com.mindspore.flclient.FLLiteClient;
import com.mindspore.flclient.FLParameter;
import com.mindspore.flclient.LocalFLParameter;
import com.mindspore.flclient.common.FLLoggerGenerater;
import com.mindspore.flclient.model.RunType;

import java.util.logging.Logger;

/**
 * description
 *
 * @author : [zhangzhaoju]
 * @since : [2022/5/18]
 */
public class ModelEvaluater extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(ModelEvaluater.class.toString());
    private static String actionName = ModelEvaluater.class.toString();

    public ModelEvaluater(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        // evaluate model after getting model from server
        if (!flParameter.getDataMap().containsKey(RunType.EVALMODE)) {
            LOGGER.info("Data map set by user does not contain evaluation dataset, " +
                    "don't evaluate the model after getting model from server.");
            return FLClientStatus.SUCCESS;
        }

        return flLiteClient.evaluateModel();
    }
}
