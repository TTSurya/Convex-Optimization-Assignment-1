#2C1
import cvxpy as cp
import numpy as np

# Given data
A = np.array([[1,0,0,0,0],
              [0.8,1,0,0,0],
              [-0.2,0.8,1,0,0],
              [0.5,-0.2,0.8,1,0],
              [0,0.5,-0.2,0.8,1]], dtype=float)

B = np.array([[1.0, -1.0, 0.0, 0.0, 1.0],
              [2.8, -0.8, 1.0, -1.0, 0.8],
              [2.4, 1.2, 1.8, -1.8, -1.2],
              [2.9, -1.7, 0.6, -0.6, 1.7],
              [0.4, -1.8, -0.7, 0.7, 1.8]], dtype=float)

X = cp.Variable((5,5)) # Minimize over x, in R_5x5

# Use module function to solve
prob = cp.Problem(cp.Minimize(cp.normNuc(X)), [A@X==B])
prob.solve()

print(f"Optimal nuclear norm:{prob.value:.4f}")
print("Optimizer X:\n[", *[[f"{x[i]:.2f}" for i in range(len(x))] for x in X.value], "]", sep="\n")
