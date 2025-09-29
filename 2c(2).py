#2C2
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

# Add diagonal noise
np.random.seed(0)  # set seed
N = np.zeros((5,5))
for i in range(5):
    N[i,i] = np.random.normal(0, np.sqrt(0.1))

B_noisy = B + N

X = cp.Variable((5,5)) # Minimize over x in R_5x5

# Expected squared Frobenius norm is 0.5 
epsilon = np.sqrt(0.5)

# Use module function to solve
prob = cp.Problem(cp.Minimize(cp.normNuc(X)), [cp.norm(A@X - B_noisy, "fro") <= epsilon])
prob.solve()

# Results
print(f"Optimal nuclear norm (noisy): {prob.value:.4f}")
print("Optimizer X (noisy): ")
for row in X.value:
    print([f"{xi:.2f}" for xi in row])
