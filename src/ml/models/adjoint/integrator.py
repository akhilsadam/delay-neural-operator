import torch
import torch.nn as nn

def euler(f, t, t_final, u_vars, n_steps, direction):  # TODO check
    dt = t_final - t
    h = direction * dt / n_steps

    for _ in range(n_steps):
        du_s = f(t, u_vars)
        
        for u, du in zip(u_vars, du_s):
            u = u + h * du
        
        t = t + h

    return u_vars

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

class BasicIntegrator(): # that is, not differentiable
    def __init__(self, method='euler', tol=1e-3, n_steps=100):
        self.method = method
        self.tol = tol
        self.n_steps = n_steps

    def integrate_forward(self, f, t, t_final, u_vars, options={}, direction=1.0):
        match self.method:
            case 'euler':
                return self.euler(f, t, t_final, u_vars, self.n_steps, direction)
            # case 'rk4':
            #     return self.rk4(f, t, t_final, self.n_steps, u_vars)
            case _:
                raise ValueError(f"Unknown method: {self.method}")
            
    def integrate_backward(self, f, t, t_final, u_vars, options={}):
        f2 = lambda t, u_vars: -f(t, u_vars)
        return self.integrate_forward(f2, t, t_final, u_vars, options, direction=-1.0)


