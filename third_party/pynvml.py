def nvmlInit(): pass
def nvmlDeviceGetCount(): return 1
def nvmlDeviceGetHandleByIndex(i): return i
class _Mem: used = 0
def nvmlDeviceGetMemoryInfo(h): return _Mem()
