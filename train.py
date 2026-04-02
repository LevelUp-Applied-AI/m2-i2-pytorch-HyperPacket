"""
Integration 2 — PyTorch: Housing Price Prediction
Module 2 — Programming for AI & Data Science

Complete each section below. Remove the TODO: comments and pass statements
as you implement each section. Do not change the overall structure.

Before running this script, install PyTorch:
    pip install torch --index-url https://download.pytorch.org/whl/cpu
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ─── Model Definition ─────────────────────────────────────────────────────────

class HousingModel(nn.Module):
    """Neural network for predicting housing prices from property features.

    Architecture: Linear(5, hidden) -> ReLU -> Linear(hidden, 1)
    """

    def __init__(self, hidden_size=32):
        """Define the model layers."""
        super().__init__()
        self.layer1 = nn.Linear(5, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """Define the forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (N, 5).

        Returns:
            torch.Tensor: Predictions of shape (N, 1).
        """
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


# ─── Main Training Script ─────────────────────────────────────────────────────

def main():
    """Load data, train HousingModel, and save predictions."""

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    df = pd.read_csv('data/housing.csv')
    print(f"Shape of the DataFrame: {df.shape}")

    # Train/Test Split (80/20)
    train_size = int(0.8 * len(df))
    # using a fixed seed for reproducible split
    indices = np.random.RandomState(seed=42).permutation(len(df))
    train_idx, test_idx = indices[:train_size], indices[train_size:]
    
    df_train = df.iloc[train_idx]
    df_test = df.iloc[test_idx]

    # ── 2. Separate Features and Target ──────────────────────────────────────
    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    X_train = df_train[feature_cols]
    y_train = df_train[['price_jod']]
    X_test = df_test[feature_cols]
    y_test = df_test[['price_jod']]

    # Keep full dataset around for saving total predictions at the end
    X = df[feature_cols]
    y = df[['price_jod']]

    # ── 3. Standardize Features ───────────────────────────────────────────────
    # Fit mean/std on training data only to prevent data leakage
    X_mean = X_train.mean()
    X_std = X_train.std()
    
    X_scaled_train = (X_train - X_mean) / X_std
    X_scaled_test = (X_test - X_mean) / X_std
    X_scaled_full = (X - X_mean) / X_std

    # ── 4. Convert to Tensors ─────────────────────────────────────────────────
    X_tensor_train = torch.tensor(X_scaled_train.values, dtype=torch.float32)
    y_tensor_train = torch.tensor(y_train.values, dtype=torch.float32)
    X_tensor_test = torch.tensor(X_scaled_test.values, dtype=torch.float32)
    y_tensor_test = torch.tensor(y_test.values, dtype=torch.float32)
    X_tensor_full = torch.tensor(X_scaled_full.values, dtype=torch.float32)
    
    print(f"X_tensor_train.shape: {X_tensor_train.shape}")
    print(f"y_tensor_train.shape: {y_tensor_train.shape}")

    # ── 5. Instantiate Model, Loss, and Optimizer ─────────────────────────────
    model = HousingModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # ── 6. Training Loop ──────────────────────────────────────────────────────
    num_epochs = 100
    
    train_losses = []
    test_losses = []

    for epoch in range(num_epochs):
        model.train()
        predictions = model(X_tensor_train)
        loss = criterion(predictions, y_tensor_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        # Test Evaluation
        model.eval()
        with torch.no_grad():
            test_predictions = model(X_tensor_test)
            test_loss = criterion(test_predictions, y_tensor_test)
            test_losses.append(test_loss.item())

        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch:3d}: Loss = {loss.item():.4f} | Test Loss = {test_loss.item():.4f}")

    # Evaluation Metrics: MAE and R²
    actuals_np_train = y_tensor_train.numpy().flatten()
    predictions_np_train = model(X_tensor_train).detach().numpy().flatten()
    
    actuals_np_test = y_tensor_test.numpy().flatten()
    predictions_np_test = test_predictions.numpy().flatten()
    
    mae_train = np.mean(np.abs(actuals_np_train - predictions_np_train))
    ssr_train = np.sum((actuals_np_train - predictions_np_train)**2)
    sst_train = np.sum((actuals_np_train - np.mean(actuals_np_train))**2)
    r2_train = 1 - (ssr_train / sst_train)
    
    mae_test = np.mean(np.abs(actuals_np_test - predictions_np_test))
    ssr_test = np.sum((actuals_np_test - predictions_np_test)**2)
    sst_test = np.sum((actuals_np_test - np.mean(actuals_np_test))**2)
    r2_test = 1 - (ssr_test / sst_test)
    
    print("-" * 30)
    print("Metrics:")
    print(f"Train - MAE: {mae_train:.2f}, R²: {r2_train:.4f}")
    print(f"Test  - MAE: {mae_test:.2f}, R²: {r2_test:.4f}")
    print("-" * 30)

    # Visualizations
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training and Test Loss Curves')
    plt.legend()
    plt.savefig('loss_curve.png')
    print("Saved loss_curve.png")

    plt.figure()
    plt.scatter(actuals_np_test, predictions_np_test, alpha=0.7)
    min_val = min(actuals_np_test.min(), predictions_np_test.min())
    max_val = max(actuals_np_test.max(), predictions_np_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('Actual Price (JOD)')
    plt.ylabel('Predicted Price (JOD)')
    plt.title('Actual vs Predicted Prices (Test Set)')
    plt.savefig('predictions_plot.png')
    print("Saved predictions_plot.png")

    # ── 7. Save Predictions ───────────────────────────────────────────────────
    with torch.no_grad():
        final_predictions = model(X_tensor_full)
        
    predictions_np = final_predictions.numpy()
    actuals_np = y.values
    
    results_df = pd.DataFrame({
        'actual': actuals_np.flatten(),
        'predicted': predictions_np.flatten()
    })
    results_df.to_csv('predictions.csv', index=False)
    print("Saved predictions.csv")


if __name__ == "__main__":
    main()
