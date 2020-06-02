import sys
def run_compiler(op_json):
    """
    run AKG compiler to compile op with subprocess

    Args:
        op_json (str): json string of the op

    Returns:
        result type, result.
    """
    p = __import__("akg", globals(), locals(), ['ms'], 0)
    func = getattr(p.ms, "compilewithjson")
    res = func(op_json)
    if not res:
        raise ValueError("Compile error")

if __name__ == "__main__":
    run_compiler(sys.argv[1])