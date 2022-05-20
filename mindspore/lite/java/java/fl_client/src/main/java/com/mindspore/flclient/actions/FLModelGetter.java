package com.mindspore.flclient.actions;

import com.mindspore.flclient.*;
import com.mindspore.flclient.common.FLLoggerGenerater;

import java.util.logging.Logger;

import static com.mindspore.flclient.FLParameter.MAX_WAIT_TRY_TIME;
import static com.mindspore.flclient.FLParameter.SLEEP_TIME;

/**
 * description
 *
 * @author : [zhangzhaoju]
 * @since : [2022/5/18]
 */
public class FLModelGetter extends FLBaseAction {
    private static Logger LOGGER = FLLoggerGenerater.getModelLogger(FLModelGetter.class.toString());
    private static String actionName = FLModelGetter.class.toString();
    private int waitTryTime = 0;
    /**
     * Maximum number of times to wait some time and then repeat the same request.
     */
    public static final int MAX_WAIT_TRY_TIME = 18;

    public FLModelGetter(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        super(flLiteClient, flParameter, localFLParameter);
    }

    private Boolean waitTryTimeExceedsLimit() {
        if (waitTryTime > MAX_WAIT_TRY_TIME) {
            LOGGER.severe("[waitTryTimeExceedsLimit] the waitTryTime exceeds the limit, current " +
                    "waitTryTime is: " + waitTryTime + " the limited time is: " + MAX_WAIT_TRY_TIME);
            return true;
        }
        return false;
    }

    private void waitSomeTime() {
        if (flParameter.getSleepTime() != 0) {
            Common.sleep(flParameter.getSleepTime());
        } else {
            Common.sleep(SLEEP_TIME);
        }
    }

    @Override
    public String getActionName() {
        return actionName;
    }

    @Override
    public FLClientStatus doAction() {
        FLClientStatus curStatus = flLiteClient.getModel();
        waitTryTime = 0;
        while (curStatus == FLClientStatus.WAIT) {
            waitTryTime += 1;
            if (waitTryTimeExceedsLimit()) {
                curStatus = FLClientStatus.FAILED;
                break;
            }
            if (localFLParameter.isStopJobFlag()) {
                LOGGER.info("the stopJObFlag is set to true, the job will be stop");
                curStatus = FLClientStatus.FAILED;
                break;
            }
            waitSomeTime();
            curStatus = flLiteClient.getModel();
        }
        return curStatus;
    }
}
