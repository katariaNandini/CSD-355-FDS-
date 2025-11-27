"""
Test script to verify the PCA K-means clustering notebook code works correctly.
This simulates key parts of the notebook to check for errors.
"""
import sys
import os
from pathlib import Path

# Change to Clustering directory
clustering_dir = Path(__file__).parent / "Clustering"
os.chdir(clustering_dir)

print("=" * 60)
print("Testing PCA K-Means Clustering Notebook Components")
print("=" * 60)

try:
    # Test imports
    print("\n1. Testing imports...")
    from sklearn.cluster import KMeans
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from scipy import spatial
    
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
    
    # Test data concatenation (new method)
    print("\n3. Testing data concatenation...")
    devices = []
    labels = []
    for i in range(1, 9):
        fname = f"{i}.benign.csv"
        df = pd.read_csv(fname)
        devices.append(df)
        labels.append(pd.Series([i] * len(df)))
    
    all_benign = pd.concat(devices, ignore_index=True)
    labels_combined = pd.concat(labels, ignore_index=True)
    print(f"   ✓ Combined data shape: {all_benign.shape}")
    print(f"   ✓ Combined labels shape: {labels_combined.shape}")
    
    # Test scaling
    print("\n4. Testing data scaling...")
    scaler = StandardScaler()
    scaler.fit(all_benign)
    all_benign_scaled = scaler.transform(all_benign)
    print(f"   ✓ Data scaled: {all_benign_scaled.shape}")
    
    # Test PCA
    print("\n5. Testing PCA dimensionality reduction...")
    pca = PCA(n_components=10)
    pca.fit(all_benign_scaled)
    all_benign_pca = pca.transform(all_benign_scaled)
    print(f"   ✓ PCA applied: {all_benign_pca.shape}")
    print(f"   ✓ Variance explained: {pca.explained_variance_[0]:.2f} for first component")
    
    # Test KMeans (with small subset for speed)
    print("\n6. Testing KMeans clustering...")
    test_data = all_benign_pca[:1000]  # Use small subset for testing
    kmeans = KMeans(n_clusters=5, random_state=0, max_iter=1000, n_init=10)
    kmeans.fit(test_data)
    print(f"   ✓ KMeans fitted: {kmeans.n_clusters} clusters")
    
    # Test seaborn catplot (new method)
    print("\n7. Testing seaborn plotting...")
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
    print("✓ All tests passed! PCA K-means notebook should work correctly.")
    print("=" * 60)
    
except Exception as e:
    print(f"\n✗ Test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

