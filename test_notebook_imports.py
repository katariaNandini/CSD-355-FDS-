"""
Test script to verify notebook imports work correctly.
"""
import sys

print("Testing notebook-style imports...")
print("=" * 60)

# Test TensorFlow/Keras setup
import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")

# Test random seed setup (as in notebook)
seed_value = 0
import os
import numpy as np
import random

os.environ['PYTHONHASHSEED'] = str(seed_value)
random.seed(seed_value)
np.random.seed(seed_value)

# TensorFlow 2.x compatibility (from notebook)
try:
    tf.random.set_seed(seed_value)
    print("✓ TensorFlow 2.x random seed set")
except AttributeError:
    tf.compat.v1.set_random_seed(seed_value)
    print("✓ TensorFlow 1.x compatibility random seed set")

# Test Keras imports
try:
    from keras.models import Sequential
    from keras.layers import Dense, Input
    from keras import regularizers, Model
    from keras import backend
    print("✓ Keras imports successful (standalone keras)")
except ImportError:
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Input
        from tensorflow.keras import regularizers, Model
        from tensorflow.keras import backend
        print("✓ Keras imports successful (tensorflow.keras)")
    except ImportError as e:
        print(f"✗ Keras imports failed: {e}")
        sys.exit(1)

# Test sklearn imports
try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.manifold import TSNE
    print("✓ scikit-learn imports successful")
except ImportError as e:
    print(f"✗ scikit-learn imports failed: {e}")
    sys.exit(1)

# Test other imports
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import spatial
    print("✓ Other imports (pandas, matplotlib, seaborn, scipy) successful")
except ImportError as e:
    print(f"✗ Other imports failed: {e}")
    sys.exit(1)

# Test data loading
try:
    import pandas as pd
    from pathlib import Path
    
    # Check if we can load one of the CSV files
    dim_reduction_dir = Path(__file__).parent / "Dimensionality Reduction"
    test_file = dim_reduction_dir / "1.benign.csv"
    
    if test_file.exists():
        df = pd.read_csv(test_file)
        print(f"✓ Successfully loaded test CSV file: {test_file}")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {len(df.columns)}")
    else:
        print(f"✗ Test CSV file not found: {test_file}")
        print("  Run: python prepare_data.py")
        sys.exit(1)
except Exception as e:
    print(f"✗ Data loading test failed: {e}")
    sys.exit(1)

print("=" * 60)
print("✓ All notebook imports and basic functionality tests passed!")
print("=" * 60)

