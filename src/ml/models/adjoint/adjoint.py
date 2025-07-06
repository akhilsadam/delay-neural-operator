import torch
import torch.nn as nn
from lightning.pytorch import LightningModule

# assuming f(t, u) is the derivative function we will integrate

# integrator is an object that has # of backward steps / adaptive integration etc.
# predefined along with the integration method
# - integrate(f, t, t_final, u-vars, options)

class SampleHold: # aka a left-Riemann sum
    def __init__(self, t):
        self.t = t
        
    def accumulate(self, f_u, adjoint, t):
        dt = torch.abs(self.t - t) # assuming backward integration
        # integrate -adjoint @ d(f_u)_dh over the interval
        torch.autograd.backward(f_u, dt * adjoint, retain_graph=True) 
        
        self.t = t

class BasicAdjointMethod(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, integrator, f, t_initial, t_final, u, options={}):

        with torch.no_grad():
            f_lambda = lambda t, u: [f(t, u[0]),] # single output function
            u_final = integrator.integrate(f, t_initial, t_final, [u], options)[0]
        u_final.requires_grad_()
        
        ctx.integrator = integrator
        ctx.f = f
        ctx.options = options
        
        ctx.save_for_backward(u, t_initial, u_final, t_final)
        return u_final
    
    @staticmethod
    def backward(ctx, grad_output):
        u_initial, t_initial, u, t = ctx.saved_tensors
                                        
        options = ctx.options
        f = ctx.f
        integrator = ctx.integrator
                                                                          
        adjoint = grad_output
        
        def _derivatives(t, args, accumulator=None):
            u, adjoint = args
            with torch.enable_grad():
                t.requires_grad_(True)
                u.requires_grad_(True)
                f_u = f(t, u)
                
                adjoint_f_grad_t, adjoint_f_grad_u = torch.autograd.grad(f_u, (t, u), - adjoint, allow_unused=True, retain_graph=True)
                
            with torch.no_grad():
                if accumulator is not None:
                    accumulator.accumulate(f_u, adjoint, t)
                    
                
                d_adjoint_dt = adjoint_f_grad_u # - adjoint * f_grad_u
                d_u_dt = f_u
                
            return d_u_dt, d_adjoint_dt

        
        def d_grad_dt(t, t_query, args):
            u, adjoint = args
            
            accumulator = SampleHold(t)
            derivatives = lambda t, args: _derivatives(t, args, accumulator=accumulator)
            
            u_prev, adjoint_prev = integrator.integrate(derivatives, t, t_query, [u, adjoint], options)
            updated_args = u_prev, adjoint_prev
                        
            return updated_args
        
        # TODO implement the proper outer integration?
        # below cheap sample-hold integration that skips outer loop
        u_hat_initial, adjoint_initial = d_grad_dt(t, t_initial, [u, adjoint])
        
        if 'consistency_loss' in options:
            options['consistency_loss'](u_hat_initial, u_initial).backward(retain_graph=True)
            
        adjoint_initial.requires_grad_(True)
  
        return None,  None, None, None, adjoint_initial, None



class DiscreteMZAdjointMethod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, integrator, f, t_initial, t_final, u, options={}):
        # assuming BTC... format for u, so T is time snapshots.
        # so delta_t or snapshot delay is defined as (t_final - t_initial) / (T)
        # since we want to create the next step.
        delta_t = (t_final - t_initial) / (u.shape[1] - 1) # BTC... format
        
        options.update({
            'save_history': True,  # save history of states
        })
        

        with torch.no_grad():
            f_lambda = lambda t, u: [f(t, u[0]),] # single output function
            u_outs, full_stacks = integrator.integrate(f, t_initial, t_final, [u], options)
            # only one variable
            u_final = u_outs[0]
            u_stack = full_stacks[0]
            
        u_final.requires_grad_()
        u_stack.requires_grad_()
        
        ctx.integrator = integrator
        ctx.f = f
        ctx.options = options
        
        ctx.save_for_backward(u, t_initial, u_final, t_final, u_stack)
        return u_final

    @staticmethod
    def backward(ctx, grad_output):
        u_initial, t_initial, u_final, t_final, u_stack = ctx.saved_tensors
        f = ctx.f
        delays = ctx.delays
        trajectory = ctx.trajectory
        
        # Adjoint state initialization
        adjoint = grad_output.clone()
        adjoint_trajectory = {float(t_final): adjoint.clone()}
        
        # Adjoint ODE system (backward in time)
        def adjoint_ode(t, a):
            # Get current state and delayed states
            t_float = float(t)
            u_t = trajectory[t_float]
            delayed_states = [trajectory.get(max(0, t_float - d.item()), ctx.history(t - d)) 
                             for d in delays]
            
            # Compute vector-Jacobian products
            with torch.enable_grad():
                u_t = u_t.requires_grad_(True)
                delayed_states = [s.requires_grad_(True) for s in delayed_states]
                f_val = f(t, u_t, *delayed_states)
                
                # Current time derivative
                vjp_u, *vjp_delays = torch.autograd.grad(
                    f_val, [u_t] + delayed_states, -a, 
                    retain_graph=True, allow_unused=True
                )
            
            # Sum contributions from delays
            dadt = vjp_u if vjp_u is not None else 0
            for d, vjp_d in zip(delays, vjp_delays):
                if vjp_d is not None:
                    target_time = t + d.item()
                    if target_time in adjoint_trajectory:
                        adjoint_trajectory[target_time] = adjoint_trajectory.get(target_time, 0) + vjp_d
            
            return dadt

        # Backward integration
        with torch.no_grad():
            adjoint_initial = ctx.integrator.integrate(
                adjoint_ode, t_final, t_initial, adjoint, ctx.options
            )
        
        return None, None, None, None, adjoint_initial, None

    @staticmethod
    def _get_delayed(t, current, trajectory):
        return [trajectory.get(max(0, float(t) - d.item()), ctx.history(t - d)) 
                for d in ctx.delays]


