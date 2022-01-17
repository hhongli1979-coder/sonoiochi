package com.mindspore.flclient.compress;

import java.util.HashMap;
import java.util.Map;

import static mindspore.schema.CompressType.NO_COMPRESS;
import static mindspore.schema.CompressType.QUANT_MIN_MAX_8;

/**
 * The compress mod.
 *
 * @since 2021-12-21
 */

public class CompressMode {
    // compress type -> num bits
    public static final Map<Byte, Integer> COMPRESS_TYPE_MAP = new HashMap<>();

    static {
        COMPRESS_TYPE_MAP.put(NO_COMPRESS, -1);
        COMPRESS_TYPE_MAP.put(QUANT_MIN_MAX_8, 8);
    }

}