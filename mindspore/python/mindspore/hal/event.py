class Event():
    def __init__(self):
        # Use _c_expression hal class.

    def synchronize():
        """
        Wait for tasks captured by this event to complete.
        """
        return

    def record(stream: Stream):
        """
        Record event in specified stream.
        This event captures tasks on specified stream at the time of this call.
        """
        return

    def wait(stream: Stream):
        """
        Make the specified stream wait on this event.
        The specified stream will wait till the tasks captured by this event are completed.
        """
        return
    
    def query():
        """
        Query completion status of all tasks captured by this event.
        """
        return
    

def elapsed_time(start_event: Event, end_event: Event):
    """
    Return the elapsed time between two events.
    """
    return