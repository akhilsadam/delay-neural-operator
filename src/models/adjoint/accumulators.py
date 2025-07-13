import torch


class SampleHold: # aka a left-Riemann sum
    def __init__(self, t):
        self.t = t
        
    def accumulate(self, f_u, adjoint, t):
        dt = torch.abs(self.t - t) # assuming backward integration
        # integrate -adjoint @ d(f_u)_dh over the interval
        torch.autograd.backward(f_u, dt * adjoint, retain_graph=True) 
        
        self.t = t


class AdjointAccumulator:
    def __init__(self, k):
        self.stack = None
        self.k = k
        assert self.k > 1, "If k <= 1, no accumulation is needed. Use a simpler NODE network."
        
        # example of stacking
        ########################
        #
        #
        # 3_3               [xx------------------] # add to stack
        # 3_2         [-----xx------------] # from stack
        # 3_1   [-----------xx-------] # from stack
        #
        # 2_1        [xx------------------] # add to stack
        # 2_0   [-----xx-------------] # from stack
        #
        # 1     [xx------------------] # add to stack
        #       t_1   -1    -2    -3   -4   -5   -6   -7   -8   -9
        #
        
        # example of diagonal sum
        #
        #   [xx------------------] # 3_3
        #   [-----xx------------] # 3_2
        #   [-----------xx-------] # 3_1
        #
    
    def accumulate(self, adjoint_f_grad_u):
        if self.stack is None:
            self.stack = adjoint_f_grad_u[:,None,...] # B, adjoint_f_grad_u [kitkat bar] start time, t
        else:
            self.stack = torch.cat((self.stack[:,-self.k+1:,...], adjoint_f_grad_u[:,None,...]), dim=1)
            
        return self.get_stack()
        
    def get_stack(self):
        # select out the diagonal elements
        # print(f"stack shape: {self.stack.shape}")
        diag = torch.diagonal(self.stack, dim1=1, dim2=2)  # B, k, C, ...
        # print(f"diag shape: {diag.shape}")
        return (diag[:,None,:,...,0])  # return dummy time: B, T=1, C, ...
        
    def last_adjoint(self):
        if self.stack is None:
            return None
        return self.stack[:,-1,...]    
    