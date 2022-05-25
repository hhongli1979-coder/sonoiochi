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
 * @author : [zhangzhaoju]
 * @since : [2022/5/18]
 */
public class DpNormClipUpdater extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(DpNormClipUpdater.class.toString());
    private static String actionName = DpNormClipUpdater.class.toString();

    public DpNormClipUpdater(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        // get the feature map after averaging and update dp_norm_clip
        flLiteClient.updateDpNormClip();
        return FLClientStatus.SUCCESS;
    }
}
