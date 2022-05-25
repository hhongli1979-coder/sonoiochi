package com.mindspore.flclient.actions;

import com.mindspore.flclient.FLClientStatus;
import com.mindspore.flclient.FLLiteClient;
import com.mindspore.flclient.FLParameter;
import com.mindspore.flclient.LocalFLParameter;
import com.mindspore.flclient.common.FLLoggerGenerater;

import java.util.Map;
import java.util.logging.Logger;

/**
 * description
 *
 * @author : zhangzhaoju
 * @since : 2022/5/18
 */
public class FeatureMaskGetter extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(FeatureMaskGetter.class.toString());
    private static String actionName = FeatureMaskGetter.class.toString();

    public FeatureMaskGetter(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        // Copy weights before training.
        Map<String, float[]> oldFeatureMap = flLiteClient.getFeatureMap();
        localFLParameter.setOldFeatureMap(oldFeatureMap);

        return flLiteClient.getFeatureMask();
    }
}
