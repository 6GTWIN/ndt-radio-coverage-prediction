"""RSRP coverage prediction with a CNN-like neural network (MLP)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

# === Configuration ===
DATA_DIR = Path(__file__).resolve().parent / "data"
RSRP_DIR = DATA_DIR / "rsrp_values"
COORDINATE_FILE = DATA_DIR / "coordinates.json"
N_TRAIN = 8  # locations 1-8 are used for training, the others for testing
N_EPOCHS = 300
LEARNING_RATE = 0.01
SEED = 0

torch.manual_seed(SEED)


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

scaler = MinMaxScaler().fit(X_train)


def to_input(points):
    """Scale (x, y) points and convert them to a tensor."""
    return torch.tensor(scaler.transform(points), dtype=torch.float32)


# === Define and train the "CNN-like" MLP ===
model = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 1),
)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

inputs = to_input(X_train)
targets = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
for epoch in range(N_EPOCHS):
    optimizer.zero_grad()
    loss = criterion(model(inputs), targets)
    loss.backward()
    optimizer.step()


def predict(points):
    """Predicted RSRP (dBm) at (x, y) points."""
    with torch.no_grad():
        return model(to_input(points)).numpy().flatten()


# === Predict over a grid covering the area ===
padding = 2.0
x_range = np.linspace(coords[:, 0].min() - padding, coords[:, 0].max() + padding, 200)
y_range = np.linspace(coords[:, 1].min() - padding, coords[:, 1].max() + padding, 200)
X_grid, Y_grid = np.meshgrid(x_range, y_range)
grid_points = np.column_stack([X_grid.ravel(), Y_grid.ravel()])
Z_pred = predict(grid_points).reshape(X_grid.shape)

# === Evaluate on the test locations ===
y_pred = predict(X_test)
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
            edgecolors="k", s=80, label="Train")
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="viridis",
            marker="s", edgecolors="k", s=80, label="Test")
plt.title("Predicted RSRP Map with CNN")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.legend()
plt.grid(True)
plt.show()
