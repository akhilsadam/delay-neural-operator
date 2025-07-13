import torch
import torch.nn as nn
from lightning.pytorch import LightningModule

from models.adjoint.accumulators import *

# adjoint_arg_types = {
#     'BasicAdjointMethod': ['fixed','single'], # single output function, single input variable
#     'DiscreteMZAdjointMethod': ['fixed', 'regular'], # fixed timestep integration with multiple steps
# }

# assuming f(t, u) is the derivative function we will integrate

# integrator is an object that has # of backward steps / adaptive integration etc.
# predefined along with the integration method
# - integrate(f, t, t_final, u-vars, options)


class BasicAdjointMethod(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, integrator, f, t_initial, dt, n_steps, u, options={}):
        # print("BasicAdjointMethod forward called")

        with torch.no_grad():
            f_lambda = lambda t, u: [f(t, u[0]),] # single output function
            u_final = integrator.fixed_timestep_integrate(f_lambda, t_initial, dt, n_steps, [u], options)[0]
        u_final = u_final.detach()
        u_final.requires_grad_()
        
        ctx.integrator = integrator
        ctx.f = f
        ctx.dt = dt
        ctx.n_steps = n_steps
        ctx.options = options
        
        ctx.save_for_backward(u, t_initial, u_final)
        
        # print("BasicAdjointMethod forward completed")
        return u_final
    
    @staticmethod
    def backward(ctx, grad_output):
        # print("BasicAdjointMethod backward called")
        u_initial, t_initial, u = ctx.saved_tensors
        dt = ctx.dt  # time step size   
        n_steps = ctx.n_steps  # number of steps     
        options = ctx.options
        f = ctx.f
        integrator = ctx.integrator
                                        
        t = t_initial + dt * n_steps  # final time after integration (so current time)
                                
        adjoint = grad_output
        
        def _derivatives(t, args, accumulator=None):
            u, adjoint = args
            with torch.enable_grad():
                t = t.detach()
                t.requires_grad_(True)
                u = u.detach()
                u.requires_grad_(True)
                f_u = f(t, u)
                
                adjoint_f_grad_t, adjoint_f_grad_u = torch.autograd.grad(f_u, (t, u), - adjoint, allow_unused=True, retain_graph=True)
                
                # print("called autograd.grad in _derivatives")
                
            with torch.no_grad():
                accumulator.accumulate(f_u, adjoint, t)
                    
                d_adjoint_dt = adjoint_f_grad_u # - adjoint * f_grad_u
                d_u_dt = f_u
                # print("accumulator accumulated in _derivatives")
                
            return d_u_dt, d_adjoint_dt

        
        def d_grad_dt(t, _steps, args):
            u, adjoint = args
            
            accumulator = SampleHold(t)
            derivatives = lambda t, args: _derivatives(t, args, accumulator=accumulator)
            # print("derivatives function defined in d_grad_dt")            
            u_prev, adjoint_prev = integrator.fixed_timestep_integrate(derivatives, t, -dt, _steps, [u, adjoint], options)
            updated_args = u_prev, adjoint_prev
            # print("integrator fixed_timestep_integrate called in d_grad_dt")
                        
            return updated_args
        
        # TODO implement the proper outer integration?
        # below cheap sample-hold integration that skips outer loop
        u_hat_initial, adjoint_initial = d_grad_dt(t, n_steps, [u, adjoint])
        
        if 'consistency_loss' in options:
            options['consistency_loss'](u_hat_initial, u_initial).backward(retain_graph=True)
            
        adjoint_initial.requires_grad_(True)
        # print("BasicAdjointMethod backward completed")
  
        return None, None, None, None, None, adjoint_initial, None



class DiscreteMZAdjointMethod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, integrator, f, t_initial, dt, n_steps, u, options={}):
        # assuming BTC... format for u, so T is time snapshots.
        # fixed timestep integration with n_steps        
        

        with torch.no_grad():
            f_lambda = lambda t, u: [f(t, u[0]),] # single output function
            u_final = integrator.fixed_timestep_integrate(f_lambda, t_initial, dt, n_steps, [u], options)[0]
            # only one variable
            
        u_final = u_final.detach()
        u_final.requires_grad_()
        
        ctx.integrator = integrator
        ctx.f = f
        ctx.dt = dt
        ctx.n_steps = n_steps
        ctx.options = options
        
        ctx.save_for_backward(u, t_initial, u_final)
        return u_final

    @staticmethod
    def backward(ctx, grad_output):
        u_initial, t_initial, u_fwd = ctx.saved_tensors
        dt = ctx.dt  # time step size   
        n_steps = ctx.n_steps  # number of steps     
        options = ctx.options
        f = ctx.f
        integrator = ctx.integrator    
        
        # flip u_fwd to get the reverse direction
        u = u_fwd.flip(dims=(1,))  # reverse the time dimension # t_1 to t_1 -k
        k = u.shape[1]
        
        t = t_initial + dt * n_steps
        
                                        
        adjoint = grad_output[:,-1:,...] # last time step gradient, since we only support a final time-loss
        # print(f"adjoint shape: {adjoint.shape}, u shape: {u.shape}, t_initial: {t_initial}, dt: {dt}, n_steps: {n_steps}")
        
        def _derivatives(t, args, accumulator=None):
            u, adjoint = args
            with torch.enable_grad():
                t = t.detach()
                t.requires_grad_(True)
                u = u.detach()
                u.requires_grad_(True)
                f_u = f(t, u)
                
                adjoint_f_grad_t, adjoint_f_grad_u = torch.autograd.grad(f_u, (t, u), - adjoint, allow_unused=True, retain_graph=True)
                
            with torch.no_grad():
                accumulator[0].accumulate(f_u, adjoint, t)
                               
                d_adjoint_dt = accumulator[1].accumulate(adjoint_f_grad_u) # - adjoint * f_grad_u
                d_u_dt = f_u
                
                # print(f"shapes in _derivatives: d_u_dt: {d_u_dt.shape}, d_adjoint_dt: {d_adjoint_dt.shape}")
                
            return d_u_dt, d_adjoint_dt

        
        def d_grad_dt(t, _steps, args):
            u, adjoint = args
            
            accumulator = [SampleHold(t), AdjointAccumulator(k)]
            derivatives = lambda t, args: _derivatives(t, args, accumulator=accumulator)
            
            u_prev, adjoint_prev = integrator.fixed_timestep_integrate(derivatives, t, -dt, _steps, [u, adjoint], options)
            updated_args = u_prev, adjoint_prev
                        
            return updated_args[0], accumulator[1].last_adjoint()
        
        # TODO implement the proper outer integration?
        # below cheap sample-hold integration that skips outer loop
        u_hat_initial, adjoint_initial = d_grad_dt(t, n_steps, [u, adjoint])
        
        if 'consistency_loss' in options:
            options['consistency_loss'](u_hat_initial, u_initial).backward(retain_graph=True)
            
        adjoint_initial.requires_grad_(True)
  
        return None, None, None, None, None, adjoint_initial, None
    
    
    
adjoints = {
    'BasicAdjointMethod': BasicAdjointMethod,
    'DiscreteMZAdjointMethod': DiscreteMZAdjointMethod,
}
