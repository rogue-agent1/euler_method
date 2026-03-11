#!/usr/bin/env python3
"""Euler method for ODEs — zero dependencies."""
import math

def euler(f, y0, t0, t1, h):
    t, y = t0, y0; ts, ys = [t], [y]
    while t < t1 - h/2:
        y = y + h * f(t, y); t += h
        ts.append(t); ys.append(y)
    return ts, ys

def improved_euler(f, y0, t0, t1, h):
    """Heun's method (2nd order)."""
    t, y = t0, y0; ts, ys = [t], [y]
    while t < t1 - h/2:
        k1 = f(t, y); k2 = f(t+h, y+h*k1)
        y = y + h/2*(k1+k2); t += h
        ts.append(t); ys.append(y)
    return ts, ys

def rk4(f, y0, t0, t1, h):
    t, y = t0, y0; ts, ys = [t], [y]
    while t < t1 - h/2:
        k1 = h*f(t, y); k2 = h*f(t+h/2, y+k1/2)
        k3 = h*f(t+h/2, y+k2/2); k4 = h*f(t+h, y+k3)
        y = y + (k1+2*k2+2*k3+k4)/6; t += h
        ts.append(t); ys.append(y)
    return ts, ys

def test():
    # dy/dt = y, y(0)=1 → y = e^t
    f = lambda t, y: y
    _, ys_e = euler(f, 1, 0, 1, 0.01)
    _, ys_h = improved_euler(f, 1, 0, 1, 0.01)
    _, ys_r = rk4(f, 1, 0, 1, 0.01)
    exact = math.e
    err_e = abs(ys_e[-1]-exact)
    err_h = abs(ys_h[-1]-exact)
    err_r = abs(ys_r[-1]-exact)
    assert err_r < err_h < err_e  # RK4 best
    print(f"Euler: {ys_e[-1]:.6f} (err={err_e:.2e})")
    print(f"Heun:  {ys_h[-1]:.6f} (err={err_h:.2e})")
    print(f"RK4:   {ys_r[-1]:.6f} (err={err_r:.2e})")
    print(f"Exact: {exact:.6f}")
    print("All tests passed!")

if __name__ == "__main__": test()
