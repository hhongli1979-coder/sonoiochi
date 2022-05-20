package com.mindspore.flclient.actions;

import com.mindspore.flclient.FLClientStatus;
import com.mindspore.flclient.FLLiteClient;
import com.mindspore.flclient.FLParameter;
import com.mindspore.flclient.LocalFLParameter;

/**
 * description Base class of fl job actions
 * @author       : zhangzhaoju
 * @since  : 2022/5/18
 */
public abstract class FLBaseAction {
    protected FLLiteClient flLiteClient;
    protected FLParameter flParameter;
    protected LocalFLParameter localFLParameter;

    public FLBaseAction(FLLiteClient flLiteClient, FLParameter flParameter, LocalFLParameter localFLParameter) {
        this.flLiteClient = flLiteClient;
        this.flParameter = flParameter;
        this.localFLParameter = localFLParameter;
    }
    public abstract FLClientStatus doAction();
    public abstract String getActionName();
}
