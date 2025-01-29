import torch
import torch.nn as nn

# assuming f(t, u, options) is the derivative function we will integrate

# integrator is an object that has # of backward steps / adaptive integration etc.
# predefined along with the integration method
# - integrate_forward(f, t, t_final, u-vars, options)
# - integrate_backward(f, t, t_initial, u-vars, options)

class SampleHold: # aka a left-Riemann sum
    def __init__(self, t):
        self.t = t
        
    def accumulate(self, f_u, adjoint, t):
        dt = self.t - t # assuming backward integration
        # integrate -adjoint @ d(f_u)_dh over the interval
        torch.autograd.backward(f_u, - dt * adjoint, retain_graph=True) 
        self.t = t

class BasicAdjointMethod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, integrator, f, t_initial, t_final, u, options={}):
        
        with torch.no_grad():
            u_final = integrator.integrate_forward(f, t_initial, t_final, [u], options)
        u_final.requires_grad_(True)
        
        ctx.save_for_backward(integrator, f, u, t_initial, u_final, t_final, options)
        return u_final
    
    @staticmethod
    def backward(ctx, grad_output):
        integrator, f, u_initial, t_initial, u, t, options = ctx.saved_tensors
                                        
        adjoint = grad_output
        
        def _derivatives(t, *args, accumulator=None):
            u, adjoint = args
            
            with torch.enable_grad():
                u.requires_grad_(True)
            
                f_u = f(t, u, options)
                f_grad_u, f_grad_t, f_grad_args = torch.autograd.grad(f_u, (t, u, options), adjoint, allow_unused=True, retain_graph=True)
                
            with torch.no_grad():
                if accumulator is not None:
                    accumulator.accumulate(f_u, adjoint, t)
                
                d_adjoint_dt = - adjoint @ f_grad_u
                d_u_dt = f_u
                
            return d_u_dt, d_adjoint_dt

        
        def d_grad_dt(t, t_query, *args):
            u, adjoint = args
            
            accumulator = SampleHold(t)
            derivatives = lambda t, *args: _derivatives(t, *args, accumulator=accumulator)
            
            u_prev, adjoint_prev = integrator.integrate_backward(derivatives, t, t_query, [u, adjoint], options)
            updated_args = u_prev, adjoint_prev
                        
            return updated_args
        
        # TODO implement the proper outer integration?
        # below cheap sample-hold integration that skips outer loop
        u_hat_initial, adjoint_initial = d_grad_dt(t, t_initial, [u, adjoint])
        
        if 'consistency_loss' in options:
            options['consistency_loss'](u_hat_initial, u_initial).backward(retain_graph=True)
  
        return None, adjoint_initial, None, None, None
