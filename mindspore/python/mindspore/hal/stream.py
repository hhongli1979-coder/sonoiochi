class Stream():
    def __init__(self):
        # Use _c_expression hal class.

    def synchronize():
        """
        Wait for tasks on this stream to complete.
        """
        return

    def record_event(event: Event):
        """
        Record event in this stream.
        This event captures tasks on this stream at the time of this call.
        """
        return

    def wait_event(event: Event):
        """
        Wait on the specified event.
        This stream will wait till the tasks captured by this event are completed.
        """
        return

    def sync_stream(stream: Stream):
        """
        Synchronize with specified stream: wait for tasks on another stream to complete.
        """
        return
    
    def query():
        """
        Query this stream's completion status.
        """
        return

def synchronize(stream: Stream = None)
    """
    Synchronize specified stream. If stream is `None`, synchronize all streams on current device.(Each MindSpore process only occupies one device)
    """
    return

def set_cur_stream(stream: Stream):
    """
    Set current stream to specified stream.
    """
    return

def current_stream():
    """
    Return current stream used on this device.
    """
    return

def default_stream():
    """
    Return default stream on this device.
    """
    return

class StreamCtx():
    """
    All MindSpore operators within this context will be executed in the given stream.

    Args:
        ctx_stream (Stream): Stream this context wraps.
    """
    def __init__(self, ctx_stream: Stream):
        self.stream = ctx_stream

    def __enter__(self):
        return


    def __exit__(self):
        return