#1E
import cvxpy as cp
import numpy as np

# Given data
A = np.array(
    [[1, 0, 1],
     [0, 1, 1],
     [1, 1, 2]])
x = cp.Variable(3) # Minimize over x in R_3x1
b = np.array([0.2, 0.8, 0.95]) # Target

lamb = 0.1 

# Use module function to solve
prob = cp.Problem(cp.Minimize(cp.sum_squares(A@x - b) + lamb*cp.norm1(x)), [x>=0])
prob.solve()

# Results
x_opt = x.value
tol = 1e-6 # Values below which, would be treated as zero while support is calculated
support = [i+1 for i in range(len(x_opt)) if x_opt[i] > tol]  # indices of nonzero coefficients
residual = np.linalg.norm(A@x_opt - b, 2) # calculates l2 norm of Ax* - b

print("Optimal x:", [f"{comp:.2f}" for comp in x_opt])
print("Support:", support)
print(f"Residual norm ||Ax - b||_2: {residual:.4f}")
