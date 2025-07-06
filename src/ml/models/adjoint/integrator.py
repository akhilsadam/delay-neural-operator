import torch
import torch.nn as nn

class Integrator:
    @staticmethod
    def roll(u_update_vars, u_vars):
        # add the new timesteps from u_next_vars to u_vars
        u_next_vars = []
        for j in range(len(u_vars)):
            u_next_vars.append(
                torch.cat((u_vars[j][:,1:,...], u_update_vars[j]), dim=1)
            )
            
        return u_next_vars
    
    @staticmethod
    def collect(u_update_vars, stack):
        if len(stack) == 0:  # first time step
            stack = u_update_vars
        for j in range(len(u_update_vars)):
            stack[j] = torch.cat((stack[j], u_update_vars[j]), dim=1)
        return stack



def euler(f, t, u_vars, options): 
    # assuming all vars follow BTC... format
    # u_update_vars is the new time step, but must have a shape of (B, T=1, C, ...)
    du_s = f(t, u_vars)
    
    u_update_vars = []
    for j in range(len(u_vars)):
        u_update_vars.append(
                u_vars[j][:,-1:,...] + h * du_s[j]
            )
    
    return u_update_vars


def rk4(f, t, t_final, n_steps, u):  # TODO fix (generated code)
    dt = t_final - t
    h = dt / n_steps

    for i in range(n_steps):
        k1 = f(t, u)
        k2 = f(t + h / 2, u + h / 2 * k1)
        k3 = f(t + h / 2, u + h / 2 * k2)
        k4 = f(t + h, u + h * k3)

        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h

    return u

class BasicIntegrator(nn.Module): # that is, not differentiable
    def __init__(self, adjoint_method, method='euler', tol=1e-3, n_steps=10):
        super().__init__()
        self.method = method
        self.tol = tol
        self.n_steps = n_steps
        self.adjoint_method = adjoint_method
        
    def forward(self, f, t_initial, t_final, u, options={}):
        u.requires_grad_()
        return self.adjoint_method.apply(self, f, t_initial, t_final, u, options)
    
    def integrate(self, *args, **kwargs):
        return self.fixed_timestep_integrate(*args, **kwargs)

    def fixed_timestep_integrate(self, f, t, t_final, u_vars, options={}):
        
        ### parse input
        save_history = options.get('save_history', False)
        if save_history:
            stack = Integrator.collect(u_vars, [])            
        
        ### integrator loop
        stepper = eval(self.method)
        
        dt = t_final - t
        h = dt / n_steps
        
        for _ in range(n_steps):
            
            u_update_vars = stepper(f, t, u_vars, options)
            u_vars = Integrator.roll(u_update_vars, u_vars)  # update the timeseries
            t = t + h
            
            ### optional stuff
            if save_history: 
                stack = Integrator.collect(u_update_vars, stack)
            
            
        ### optional output
        if save_history: 
            return u_vars, stack
        
        return u_vars



