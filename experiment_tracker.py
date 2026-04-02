import time
import json
import itertools
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from train import HousingModel

def load_and_prep_data():
    df = pd.read_csv('data/housing.csv')
    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    
    X = df[feature_cols]
    y = df[['price_jod']]
    
    # Shuffle indices with fixed seed
    torch.manual_seed(42)
    X_tensor = torch.tensor(X.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)
    
    indices = torch.randperm(len(X_tensor))
    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]
    
    # Split
    split = int(0.8 * len(X_tensor))
    X_train_raw, X_test_raw = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]
    
    # Standardize based on train set only -> prevents leakage
    X_mean = X_train_raw.mean(dim=0)
    X_std = X_train_raw.std(dim=0)
    
    X_train = (X_train_raw - X_mean) / X_std
    X_test = (X_test_raw - X_mean) / X_std
    
    return X_train, y_train, X_test, y_test

def run_experiment(config, data):
    X_train, y_train, X_test, y_test = data
    
    # Fix seed for true weight initialization parity between runs
    torch.manual_seed(42)
    
    model = HousingModel(hidden_size=config['hidden_size'])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    start_time = time.time()
    
    # Train
    model.train()
    for _ in range(config['num_epochs']):
        pred = model(X_train)
        loss = criterion(pred, y_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    final_train_loss = loss.item()
    duration = time.time() - start_time
    
    # Eval
    model.eval()
    with torch.no_grad():
        test_pred = model(X_test)
        final_test_loss = criterion(test_pred, y_test).item()
        
        test_preds_np = test_pred.numpy().flatten()
        test_actual_np = y_test.numpy().flatten()
        
        mae = float(np.mean(np.abs(test_actual_np - test_preds_np)))
        
        ss_res = np.sum((test_actual_np - test_preds_np) ** 2)
        ss_tot = np.sum((test_actual_np - np.mean(test_actual_np)) ** 2)
        r_squared = float(1 - (ss_res / ss_tot))
        
    return {
        'config': config,
        'final_train_loss': final_train_loss,
        'final_test_loss': final_test_loss,
        'test_mae': mae,
        'test_r2': r_squared,
        'time_s': duration
    }

def main():
    data = load_and_prep_data()
    
    # Searching params (5 x 3 x 4 = 60 configs)
    lrs = [0.1, 0.05, 0.01, 0.005, 0.001]
    hidden_sizes = [16, 32, 64]
    epochs_list = [50, 100, 200, 300]
    
    experiments = []
    combinations = list(itertools.product(lrs, hidden_sizes, epochs_list))
    print(f"Starting {len(combinations)} experiments...")
    
    for i, (lr, hs, ep) in enumerate(combinations):
        config = {'learning_rate': lr, 'hidden_size': hs, 'num_epochs': ep}
        result = run_experiment(config, data)
        experiments.append(result)
        
        if (i + 1) % 10 == 0:
            print(f"Completed {i+1}/{len(combinations)} configurations")
            
    # Save database
    with open('experiments.json', 'w') as f:
        json.dump(experiments, f, indent=4)
        
    # Leaderboard
    df_res = pd.DataFrame([{
        'LR': r['config']['learning_rate'],
        'Hidden': r['config']['hidden_size'],
        'Epochs': r['config']['num_epochs'],
        'Test MAE': r['test_mae'],
        'Test R2': r['test_r2'],
        'Time (s)': r['time_s']
    } for r in experiments])
    
    df_sorted = df_res.sort_values('Test MAE', ascending=True).reset_index(drop=True)
    df_sorted.index += 1
    
    print("\nTop 10 Configurations:")
    print("Rank | LR      | Hidden | Epochs | Test MAE    | Test R²   | Time (s)")
    print("-----|---------|--------|--------|-------------|-----------|--------")
    for rank, row in df_sorted.head(10).iterrows():
        print(f"{rank:4d} | {row['LR']:7.4f} | {int(row['Hidden']):6d} | {int(row['Epochs']):6d} | {row['Test MAE']:11.2f} | {row['Test R2']:9.4f} | {row['Time (s)']:6.2f}")
        
    # Summary Visualization
    plt.figure(figsize=(10, 6))
    for hs in hidden_sizes:
        subset = df_res[df_res['Hidden'] == hs].groupby('LR')['Test MAE'].min().reset_index()
        subset = subset.sort_values('LR')
        plt.plot(subset['LR'], subset['Test MAE'], marker='o', label=f'Hidden Size: {hs}')
        
    plt.xscale('log')
    plt.xlabel('Learning Rate (log scale)')
    plt.ylabel('Minimum Test MAE (Best over all epochs)')
    plt.title('Best Test MAE vs Learning Rate grouped by Hidden Size')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig('experiment_summary.png')
    print("\nSaved experiment_summary.png and experiments.json")

if __name__ == "__main__":
    main()
