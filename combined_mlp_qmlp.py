#!/usr/bin/env python
# coding: utf-8

import time

import matplotlib.pyplot as plt
import pennylane as qml
import torch
import torch.nn as nn
from matplotlib.colors import Normalize
from torch.utils.data import DataLoader, TensorDataset

import funcs_torch_ml_ocean_surface_backup as fqml
from ocean_surface import ocean_surface_fourier


# =============================================================================
# Plot formatting
# =============================================================================

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["font.size"] = 12
plt.rcParams["figure.titlesize"] = 16
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 8
plt.rcParams["ytick.labelsize"] = 8


# =============================================================================
# Settings
# =============================================================================

samples_train = 200
samples_test = 50
batch_size = 500
inference_batch_size = 1000

t = 0.0
Lx, Ly = 200.0, 200.0
surface_seed = 2

mlp_hidden = 35
qmlp_hidden = 20
n_outputs = 1
n_qubits = 1
n_quantum = 2  # number of data-reuploading quantum layers

epochs = 250
mlp_lrate = 5.0e-3
qmlp_lrate = 3.0e-2
weight_decay = 1.0e-5
gradient_clip_norm = 5.0

use_fourier_features = True
fourier_frequencies = (1, 2, 3, 4, 6, 8)
disable_device = False


# =============================================================================
# Device
# =============================================================================

if not disable_device and torch.cuda.is_available():
    device_name = torch.device("cuda")
elif not disable_device and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device_name = torch.device("mps")
else:
    device_name = torch.device("cpu")

pin_memory = device_name.type == "cuda"

print("=" * 78)
print("Device information")
print("=" * 78)
print(f"PyTorch version:  {torch.__version__}")
print(f"Using device:     {device_name}")
print(f"ROCm/HIP version: {torch.version.hip}")
if device_name.type == "cuda":
    print(f"GPU:              {torch.cuda.get_device_name(0)}")
print()


# =============================================================================
# Shared training data: 200 random x1 values x 200 random x2 values
# =============================================================================

x1 = torch.rand(samples_train, dtype=torch.float32) * Lx
x2 = torch.rand(samples_train, dtype=torch.float32) * Ly
X1, X2 = torch.meshgrid(x1, x2, indexing="xy")

X_coordinates = torch.cat([X1.reshape(-1, 1), X2.reshape(-1, 1)], dim=1)
Y = torch.as_tensor(ocean_surface_fourier(X1, X2, t, Lx, Ly, seed=surface_seed), dtype=torch.float32).reshape(-1, 1)


# =============================================================================
# Shared test data: 50 random x1 values x 50 random x2 values
# =============================================================================

x1_test = torch.rand(samples_test, dtype=torch.float32) * Lx
x2_test = torch.rand(samples_test, dtype=torch.float32) * Ly
X1_test, X2_test = torch.meshgrid(x1_test, x2_test, indexing="xy")

X_test_coordinates = torch.cat([X1_test.reshape(-1, 1), X2_test.reshape(-1, 1)], dim=1)
Y_test = torch.as_tensor(ocean_surface_fourier(X1_test, X2_test, t, Lx, Ly, seed=surface_seed), dtype=torch.float32).reshape(-1, 1)


# =============================================================================
# Shared input features and target scaling
# =============================================================================

def make_coordinate_features(coordinates):
    x1_normalized = 2.0 * coordinates[:, 0:1] / Lx - 1.0
    x2_normalized = 2.0 * coordinates[:, 1:2] / Ly - 1.0
    features = [x1_normalized, x2_normalized]

    if use_fourier_features:
        for frequency in fourier_frequencies:
            angle_x1 = torch.pi * frequency * x1_normalized
            angle_x2 = torch.pi * frequency * x2_normalized
            features += [torch.sin(angle_x1), torch.cos(angle_x1), torch.sin(angle_x2), torch.cos(angle_x2)]

    return torch.cat(features, dim=1).to(torch.float32)


X = make_coordinate_features(X_coordinates)
X_test = make_coordinate_features(X_test_coordinates)

y_mean = Y.mean()
y_std = Y.std(unbiased=False).clamp_min(1.0e-8)
Y_scaled = (Y - y_mean) / y_std
Y_test_scaled = (Y_test - y_mean) / y_std

train_dl = DataLoader(TensorDataset(X, Y_scaled), batch_size=batch_size, shuffle=True, pin_memory=pin_memory, drop_last=False)
test_dl = DataLoader(TensorDataset(X_test, Y_test_scaled), batch_size=batch_size, shuffle=False, pin_memory=pin_memory, drop_last=False)

print("=" * 78)
print("Shared dataset information")
print("=" * 78)
print(f"Training grid:       {tuple(X1.shape)} = {X1.numel():,} points")
print(f"Test grid:           {tuple(X1_test.shape)} = {X1_test.numel():,} points")
print(f"Model input shape:   {tuple(X.shape)}")
print(f"Training target:     {tuple(Y_scaled.shape)}")
print(f"Test target:         {tuple(Y_test_scaled.shape)}")
print()


# =============================================================================
# Classical MLP
# =============================================================================

n_inputs = X.shape[-1]
mlp_model = fqml.defNNmodel("SingleMLP", n_inputs, mlp_hidden, n_outputs, None, None, None, device_name)


# =============================================================================
# Quantum MLP
# =============================================================================

dev = qml.device("default.qubit", wires=n_qubits, shots=None)
qnode = qml.QNode(fqml.quantum_circuit, dev, interface="torch", diff_method="backprop")

q_params = 0.10 * torch.randn(n_quantum, 3, dtype=torch.float32, device=device_name)
q_params.requires_grad_(True)

qmlp_model = fqml.defNNmodel("SingleQMLP", n_inputs, qmlp_hidden, n_outputs, n_qubits, q_params, qnode, device_name)


# =============================================================================
# Optimizers, ReduceLROnPlateau schedulers, and loss
# =============================================================================

mlp_opt = torch.optim.Adam(mlp_model.parameters(), lr=mlp_lrate, weight_decay=weight_decay)
qmlp_opt = torch.optim.Adam(qmlp_model.parameters(), lr=qmlp_lrate, weight_decay=weight_decay)

mlp_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(mlp_opt, mode="min", factor=0.5, patience=10, threshold=1.0e-4, threshold_mode="rel", min_lr=1.0e-6)
qmlp_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(qmlp_opt, mode="min", factor=0.5, patience=10, threshold=1.0e-4, threshold_mode="rel", min_lr=1.0e-6)

loss_func = nn.MSELoss()


# =============================================================================
# Train the MLP first, then train the QMLP
# =============================================================================

def evaluate_standardized_loss(model):
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float32, device=device_name)
    examples = 0

    with torch.inference_mode():
        for inputs, targets in test_dl:
            inputs = inputs.to(device_name, non_blocking=pin_memory)
            targets = targets.to(device_name, non_blocking=pin_memory)
            loss = loss_func(model(inputs), targets)

            batch_examples = targets.shape[0]
            loss_sum += loss.detach() * batch_examples
            examples += batch_examples

    return (loss_sum / examples).item()


# -----------------------------------------------------------------------------
# 1. Train the classical MLP
# -----------------------------------------------------------------------------

mlp_train_history, mlp_test_history = [], []

print("=" * 78)
print("Training classical MLP")
print("=" * 78)

if device_name.type == "cuda":
    torch.cuda.synchronize()

mlp_training_start = time.perf_counter()

for epoch in range(1, epochs + 1):
    epoch_start = time.perf_counter()
    mlp_model.train()

    train_loss_sum = torch.zeros((), dtype=torch.float32, device=device_name)
    train_examples = 0

    for inputs, targets in train_dl:
        inputs = inputs.to(device_name, non_blocking=pin_memory)
        targets = targets.to(device_name, non_blocking=pin_memory)

        mlp_opt.zero_grad(set_to_none=True)
        predictions = mlp_model(inputs)
        loss = loss_func(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_model.parameters(), max_norm=gradient_clip_norm)
        mlp_opt.step()

        batch_examples = targets.shape[0]
        train_loss_sum += loss.detach() * batch_examples
        train_examples += batch_examples

    mlp_train_loss = (train_loss_sum / train_examples).item()
    mlp_test_loss = evaluate_standardized_loss(mlp_model)

    mlp_train_history.append(mlp_train_loss)
    mlp_test_history.append(mlp_test_loss)

    # The test set is only monitored. The scheduler responds to training loss.
    mlp_scheduler.step(mlp_train_loss)

    if device_name.type == "cuda":
        torch.cuda.synchronize()

    epoch_seconds = time.perf_counter() - epoch_start

    print(
        f"MLP Epoch {epoch:03d}/{epochs} | train={mlp_train_loss:.4e} | "
        f"test={mlp_test_loss:.4e} | lr={mlp_opt.param_groups[0]['lr']:.2e} | "
        f"time={epoch_seconds:.2f}s",
        flush=True,
    )

if device_name.type == "cuda":
    torch.cuda.synchronize()

mlp_training_seconds = time.perf_counter() - mlp_training_start
mlp_average_epoch_seconds = mlp_training_seconds / epochs

print()
print(f"MLP total training time:   {mlp_training_seconds / 60.0:.2f} minutes")
print(f"MLP average time/epoch:    {mlp_average_epoch_seconds:.3f} seconds")
print()
fqml.save_model(mlp_model, "./classical_model.pt")


# -----------------------------------------------------------------------------
# 2. Train the quantum MLP after the classical MLP finishes
# -----------------------------------------------------------------------------

qmlp_train_history, qmlp_test_history = [], []

print("=" * 78)
print("Training quantum MLP")
print("=" * 78)

if device_name.type == "cuda":
    torch.cuda.synchronize()

qmlp_training_start = time.perf_counter()

for epoch in range(1, epochs + 1):
    epoch_start = time.perf_counter()
    qmlp_model.train()

    train_loss_sum = torch.zeros((), dtype=torch.float32, device=device_name)
    train_examples = 0

    for inputs, targets in train_dl:
        inputs = inputs.to(device_name, non_blocking=pin_memory)
        targets = targets.to(device_name, non_blocking=pin_memory)

        qmlp_opt.zero_grad(set_to_none=True)
        predictions = qmlp_model(inputs)
        loss = loss_func(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qmlp_model.parameters(), max_norm=gradient_clip_norm)
        qmlp_opt.step()

        batch_examples = targets.shape[0]
        train_loss_sum += loss.detach() * batch_examples
        train_examples += batch_examples

    qmlp_train_loss = (train_loss_sum / train_examples).item()
    qmlp_test_loss = evaluate_standardized_loss(qmlp_model)

    qmlp_train_history.append(qmlp_train_loss)
    qmlp_test_history.append(qmlp_test_loss)

    # The test set is only monitored. The scheduler responds to training loss.
    qmlp_scheduler.step(qmlp_train_loss)

    if device_name.type == "cuda":
        torch.cuda.synchronize()

    epoch_seconds = time.perf_counter() - epoch_start

    print(
        f"QMLP Epoch {epoch:03d}/{epochs} | train={qmlp_train_loss:.4e} | "
        f"test={qmlp_test_loss:.4e} | lr={qmlp_opt.param_groups[0]['lr']:.2e} | "
        f"time={epoch_seconds:.2f}s",
        flush=True,
    )

if device_name.type == "cuda":
    torch.cuda.synchronize()

qmlp_training_seconds = time.perf_counter() - qmlp_training_start
qmlp_average_epoch_seconds = qmlp_training_seconds / epochs
combined_training_seconds = mlp_training_seconds + qmlp_training_seconds

print()
print(f"QMLP total training time:  {qmlp_training_seconds / 60.0:.2f} minutes")
print(f"QMLP average time/epoch:   {qmlp_average_epoch_seconds:.3f} seconds")
print()
fqml.save_model(qmlp_model, "quantum_model.pt")


# -----------------------------------------------------------------------------
# Speed and model-size comparison
# -----------------------------------------------------------------------------

print("=" * 78)
print("Training summary")
print("=" * 78)
print(f"MLP total time:            {mlp_training_seconds / 60.0:.2f} minutes")
print(f"MLP average time/epoch:    {mlp_average_epoch_seconds:.3f} seconds")
print(f"QMLP total time:           {qmlp_training_seconds / 60.0:.2f} minutes")
print(f"QMLP average time/epoch:   {qmlp_average_epoch_seconds:.3f} seconds")
print(f"Combined training time:    {combined_training_seconds / 60.0:.2f} minutes")

if mlp_training_seconds > 0:
    print(f"QMLP/MLP total-time ratio: {qmlp_training_seconds / mlp_training_seconds:.2f}x")

print(f"MLP parameters:            {sum(parameter.numel() for parameter in mlp_model.parameters() if parameter.requires_grad):,}")
print(f"QMLP parameters:           {sum(parameter.numel() for parameter in qmlp_model.parameters() if parameter.requires_grad):,}")
print(f"QMLP quantum parameters:   {qmlp_model.q_params.numel():,}")
print()


# =============================================================================
# Final predictions on the shared test data
# =============================================================================

def predict_in_batches(model, input_tensor):
    prediction_dl = DataLoader(TensorDataset(input_tensor), batch_size=inference_batch_size, shuffle=False, pin_memory=pin_memory)
    prediction_batches = []
    model.eval()

    with torch.inference_mode():
        for (inputs,) in prediction_dl:
            inputs = inputs.to(device_name, non_blocking=pin_memory)
            prediction_batches.append(model(inputs).detach().cpu())

    return torch.cat(prediction_batches, dim=0)


mlp_predictions_scaled = predict_in_batches(mlp_model, X_test)
qmlp_predictions_scaled = predict_in_batches(qmlp_model, X_test)

mlp_predictions = mlp_predictions_scaled * y_std + y_mean
qmlp_predictions = qmlp_predictions_scaled * y_std + y_mean

mlp_error = (mlp_predictions - Y_test).abs()
qmlp_error = (qmlp_predictions - Y_test).abs()

mlp_mse = torch.mean((mlp_predictions - Y_test).square()).item()
qmlp_mse = torch.mean((qmlp_predictions - Y_test).square()).item()
mlp_rmse = mlp_mse ** 0.5
qmlp_rmse = qmlp_mse ** 0.5
mlp_mae = mlp_error.mean().item()
qmlp_mae = qmlp_error.mean().item()


def pearson_correlation(ground_truth, predictions):
    ground_truth = ground_truth.detach().cpu().reshape(-1).to(torch.float64)
    predictions = predictions.detach().cpu().reshape(-1).to(torch.float64)
    return torch.corrcoef(torch.stack((ground_truth, predictions)))[0, 1].item()


mlp_correlation = pearson_correlation(Y_test, mlp_predictions)
qmlp_correlation = pearson_correlation(Y_test, qmlp_predictions)

print("=" * 78)
print("Final test metrics in physical ocean-height units")
print("=" * 78)
print(f"MLP:  MSE={mlp_mse:.6e}, RMSE={mlp_rmse:.6e}, MAE={mlp_mae:.6e}, Pearson r={mlp_correlation:.6f}")
print(f"QMLP: MSE={qmlp_mse:.6e}, RMSE={qmlp_rmse:.6e}, MAE={qmlp_mae:.6e}, Pearson r={qmlp_correlation:.6f}")
print()


# =============================================================================
# Figure 1: ground truth, MLP predictions, and QMLP predictions
# =============================================================================

test_x1_plot = X_test_coordinates[:, 0].numpy()
test_x2_plot = X_test_coordinates[:, 1].numpy()
test_y_plot = Y_test.reshape(-1).numpy()
mlp_prediction_plot = mlp_predictions.reshape(-1).numpy()
qmlp_prediction_plot = qmlp_predictions.reshape(-1).numpy()

z_min = min(test_y_plot.min(), mlp_prediction_plot.min(), qmlp_prediction_plot.min())
z_max = max(test_y_plot.max(), mlp_prediction_plot.max(), qmlp_prediction_plot.max())
z_margin = 0.05 * max(z_max - z_min, 1.0e-8)

fig = plt.figure(figsize=(15, 5.5))
ax_truth = fig.add_subplot(1, 3, 1, projection="3d")
ax_mlp = fig.add_subplot(1, 3, 2, projection="3d")
ax_qmlp = fig.add_subplot(1, 3, 3, projection="3d")

ax_truth.scatter(test_x1_plot, test_x2_plot, test_y_plot, s=9, color="black", marker="o", alpha=0.3, label="Ground truth")
ax_mlp.scatter(test_x1_plot, test_x2_plot, mlp_prediction_plot, s=11, color="b", marker="x", alpha=0.5, linewidths=0.6, label="MLP predictions")
ax_qmlp.scatter(test_x1_plot, test_x2_plot, qmlp_prediction_plot, s=11, color="r", marker="x", alpha=0.5, linewidths=0.6, label="QMLP predictions")

for ax, title, zlabel in [
    (ax_truth, "Test Ground Truth", "Ocean-surface height, Y"),
    (ax_mlp, "MLP Predictions", r"Predicted height, $\hat{Y}$"),
    (ax_qmlp, "QMLP Predictions", r"Predicted height, $\hat{Y}$"),
]:
    ax.set_title(title)
    ax.set_xlabel("X input, X1")
    ax.set_ylabel("X input, X2")
    ax.set_zlabel(zlabel, labelpad=8)
    ax.set_zlim(z_min - z_margin, z_max + z_margin)
    ax.view_init(elev=20, azim=-135)
    ax.legend(loc="best")

fig.suptitle(
    "MLP and QMLP Ocean-Surface Test Data\n"
    f"MLP: MSE = {mlp_mse:.6f}, r = {mlp_correlation:.6f} | "
    f"QMLP: MSE = {qmlp_mse:.6f}, r = {qmlp_correlation:.6f}"
)
fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.86))
fig.savefig("mlp_qmlp_ground_truth_vs_predictions.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# =============================================================================
# Figure 2: four loss curves
# =============================================================================

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(mlp_train_history, color="lightskyblue", linewidth=1.5, label="MLP train")
ax.plot(mlp_test_history, color="b", linewidth=1.5, label="MLP test")
ax.plot(qmlp_train_history, color="lightcoral", linewidth=1.5, label="QMLP train")
ax.plot(qmlp_test_history, color="r", linewidth=1.5, label="QMLP test")
ax.set_xlabel("Epoch")
ax.set_ylabel("Standardized MSE")
ax.set_yscale("log")
ax.set_title("MLP and QMLP Ocean-Surface Loss History")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("mlp_qmlp_loss_history.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# =============================================================================
# Figure 3: actual versus predicted, colored by shared absolute-error scale
# =============================================================================

mlp_absolute_error = mlp_error.reshape(-1).numpy()
qmlp_absolute_error = qmlp_error.reshape(-1).numpy()

plot_min = min(test_y_plot.min(), mlp_prediction_plot.min(), qmlp_prediction_plot.min())
plot_max = max(test_y_plot.max(), mlp_prediction_plot.max(), qmlp_prediction_plot.max())
plot_margin = 0.05 * max(plot_max - plot_min, 1.0e-8)
plot_min -= plot_margin
plot_max += plot_margin

error_norm = Normalize(vmin=0.0, vmax=max(mlp_absolute_error.max(), qmlp_absolute_error.max()))

# A dedicated GridSpec column keeps the colorbar completely outside the QMLP plot.
fig = plt.figure(figsize=(13, 5), constrained_layout=True)
grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.045), wspace=0.20)
axes = [fig.add_subplot(grid[0, 0])]
axes.append(fig.add_subplot(grid[0, 1], sharex=axes[0], sharey=axes[0]))
colorbar_ax = fig.add_subplot(grid[0, 2])

mlp_points = axes[0].scatter(
    test_y_plot, mlp_prediction_plot, c=mlp_absolute_error, cmap="viridis",
    norm=error_norm, s=18, alpha=0.75, edgecolors="none"
)
qmlp_points = axes[1].scatter(
    test_y_plot, qmlp_prediction_plot, c=qmlp_absolute_error, cmap="viridis",
    norm=error_norm, s=18, alpha=0.75, edgecolors="none"
)

for ax, title, mse, rmse, mae, correlation in [
    (axes[0], "MLP Actual vs. Predicted", mlp_mse, mlp_rmse, mlp_mae, mlp_correlation),
    (axes[1], "QMLP Actual vs. Predicted", qmlp_mse, qmlp_rmse, qmlp_mae, qmlp_correlation),
]:
    ax.plot(
        (plot_min, plot_max), (plot_min, plot_max), color="black",
        linestyle="--", linewidth=1.5, label="Perfect prediction"
    )
    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Actual ocean-surface height, Y")
    ax.set_ylabel(r"Predicted ocean-surface height, $\hat{Y}$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    ax.text(
        0.04, 0.96,
        f"MSE = {mse:.4e}\nRMSE = {rmse:.4e}\nMAE = {mae:.4e}\nPearson r = {correlation:.4f}",
        transform=ax.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    colorbar = fig.colorbar(mlp_points, cax=colorbar_ax)
    colorbar.set_label(r"Absolute error, $|\hat{Y} - Y|$")

    fig.savefig("mlp_qmlp_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close(fig)