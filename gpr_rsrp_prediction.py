"""RSRP coverage prediction with Gaussian Process Regression (GPR)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import mean_squared_error

# === Configuration ===
DATA_DIR = Path(__file__).resolve().parent / "data"
RSRP_DIR = DATA_DIR / "rsrp_values"
COORDINATE_FILE = DATA_DIR / "coordinates.json"
N_TRAIN = 8  # locations 1-8 are used for training, the others for testing


def mean_rsrp_dbm(idx):
    """Mean RSRP at location idx, averaged in linear scale, in dBm."""
    rsrp_dbm = np.loadtxt(RSRP_DIR / f"RSRP_{idx}.txt")
    return 10 * np.log10(np.mean(10 ** (rsrp_dbm / 10)))


# === Load the data ===
with open(COORDINATE_FILE) as f:
    coords = np.array(json.load(f)["locations"], dtype=float)
location_ids = np.arange(1, len(coords) + 1)
rsrp = np.array([mean_rsrp_dbm(i) for i in location_ids])

X_train, X_test = coords[:N_TRAIN], coords[N_TRAIN:]
y_train, y_test = rsrp[:N_TRAIN], rsrp[N_TRAIN:]

# === Train ===
kernel = C(1.0, (0.1, 10.0)) * RBF(length_scale=1.0, length_scale_bounds=(1.0, 50.0))
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=0.05, random_state=0)
gpr.fit(X_train, y_train)

# === Predict over a grid covering the area ===
padding = 2.0
x_range = np.linspace(coords[:, 0].min() - padding, coords[:, 0].max() + padding, 200)
y_range = np.linspace(coords[:, 1].min() - padding, coords[:, 1].max() + padding, 200)
X_grid, Y_grid = np.meshgrid(x_range, y_range)
grid_points = np.column_stack([X_grid.ravel(), Y_grid.ravel()])
Z_pred = gpr.predict(grid_points).reshape(X_grid.shape)

# === Evaluate on the test locations ===
y_pred = gpr.predict(X_test)
abs_errors = np.abs(y_test - y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("Absolute prediction errors at the test locations")
print("Idx\tTrue (dBm)\tPredicted (dBm)\t|Error| (dB)")
for idx, true, pred, err in zip(location_ids[N_TRAIN:], y_test, y_pred, abs_errors):
    print(f"{idx}\t{true:.2f}\t\t{pred:.2f}\t\t{err:.2f}")
print(f"\nRMSE: {rmse:.2f} dB")

# === Plot the predicted map ===
plt.figure(figsize=(12, 6))
contour = plt.contourf(X_grid, Y_grid, Z_pred, cmap="viridis", levels=100)
plt.colorbar(contour, label="Predicted RSRP (dBm)")
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="viridis",
            edgecolors="k", s=80, label="Training Points")
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="viridis",
            marker="s", edgecolors="k", s=80, label="Test Points")
plt.title("Predicted RSRP with GPR")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.legend()
plt.grid(True)
plt.show()
