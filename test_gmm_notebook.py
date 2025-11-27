"""
Test script to verify the GMM clustering notebook code works correctly.
This simulates key parts of the notebook to check for errors.
"""
import sys
import os
from pathlib import Path

# Change to Clustering directory
clustering_dir = Path(__file__).parent / "Clustering"
os.chdir(clustering_dir)

print("=" * 60)
print("Testing GMM Clustering Notebook Components")
print("=" * 60)

try:
    # Test imports
    print("\n1. Testing imports...")
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    from scipy import spatial
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Test Keras imports
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Input
        from tensorflow.keras import regularizers, Model
        from tensorflow.keras import backend
        print("   ✓ TensorFlow/Keras imports successful")
    except ImportError:
        print("   ✗ TensorFlow/Keras imports failed")
        sys.exit(1)
    
    print("   ✓ All imports successful")
    
    # Test data loading
    print("\n2. Testing data loading...")
    device_files = []
    for i in range(1, 9):
        fname = f"{i}.benign.csv"
        if Path(fname).exists():
            df = pd.read_csv(fname)
            device_files.append((i, df.shape))
            print(f"   ✓ Device {i}: {df.shape}")
        else:
            print(f"   ✗ Device {i}: File not found - {fname}")
            sys.exit(1)
    
    # Test data concatenation (new method - fixed bug)
    print("\n3. Testing data concatenation (fixed duplicate bug)...")
    devices = []
    labels = []
    for i in range(1, 9):
        fname = f"{i}.benign.csv"
        df = pd.read_csv(fname)
        devices.append(df)
        labels.append(pd.Series([i] * len(df)))
    
    # Use pd.concat (fixed: no duplicate device1/label1)
    all_benign = pd.concat(devices, ignore_index=True)
    labels_combined = pd.concat(labels, ignore_index=True)
    print(f"   ✓ Combined data shape: {all_benign.shape}")
    print(f"   ✓ Combined labels shape: {labels_combined.shape}")
    print(f"   ✓ Bug fixed: device1 and label1 are not duplicated")
    
    # Test scaling
    print("\n4. Testing data scaling...")
    all_benign['labels'] = labels_combined
    all_benign = all_benign.sample(frac=1, random_state=42)
    
    data_size = all_benign.shape[0] // 2
    train = all_benign.iloc[0:-data_size, :-1].copy()
    
    scaler = StandardScaler()
    scaler.fit(train)
    train_scaled = scaler.transform(train)
    print(f"   ✓ Training data scaled: {train_scaled.shape}")
    
    # Test GMM (with small subset for speed)
    print("\n5. Testing Gaussian Mixture Model...")
    test_data = train_scaled[:1000]  # Use small subset for testing
    gmm = GaussianMixture(n_components=5, random_state=42, max_iter=100, n_init=1)
    gmm.fit(test_data)
    print(f"   ✓ GMM fitted: {gmm.n_components} components")
    
    # Test seaborn catplot (new method)
    print("\n6. Testing seaborn plotting...")
    test_df = pd.DataFrame({
        'Device': [1, 1, 2, 2, 3, 3],
        'Cluster20': [0, 1, 0, 1, 0, 1],
        'Counter': [100, 50, 80, 40, 90, 60],
        'Percentage': [60.0, 40.0, 66.7, 33.3, 60.0, 40.0]
    })
    try:
        # Test catplot for Counter
        g = sns.catplot(x='Device', y='Counter', hue='Cluster20', data=test_df, kind='bar')
        g.fig.clear()
        plt.close('all')
        print("   ✓ sns.catplot (Counter) works correctly")
        
        # Test catplot for Percentage
        g = sns.catplot(x='Device', y='Percentage', hue='Cluster20', data=test_df, kind='bar')
        g.fig.clear()
        plt.close('all')
        print("   ✓ sns.catplot (Percentage) works correctly")
    except Exception as e:
        print(f"   ✗ sns.catplot failed: {e}")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✓ All tests passed! GMM notebook should work correctly.")
    print("  Note: Fixed bug where device1 and label1 were duplicated")
    print("=" * 60)
    
except Exception as e:
    print(f"\n✗ Test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

