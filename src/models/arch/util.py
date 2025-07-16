
def time_vmap(function):
    def wrapper(x, *args, **kwargs):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        x = function(x, *args, **kwargs)
        return x.view(B, T, *x.shape[1:])
    return wrapper

def channel_vmap(function):
    def wrapper(x, *args, **kwargs):
        B, T, C, H, W = x.shape
        x = x.view(B, T*C, H, W)
        x = function(x, *args, **kwargs)
        _, TC, _, _ = x.shape
        return x.view(B, TC // C, C, H, W)
    return wrapper