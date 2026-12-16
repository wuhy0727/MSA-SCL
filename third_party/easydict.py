class EasyDict(dict):
    def __init__(self, d=None, **kwargs):
        super().__init__()
        if d is not None:
            for k, v in dict(d).items():
                self[k] = EasyDict(v) if isinstance(v, dict) else v
        for k, v in kwargs.items():
            self[k] = EasyDict(v) if isinstance(v, dict) else v
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e
    def __setattr__(self, k, v):
        self[k] = v
    def __delattr__(self, k):
        del self[k]
