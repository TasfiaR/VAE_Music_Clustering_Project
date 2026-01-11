# VAE Music Clustering Project

## Project Overview
This project implements Variational Autoencoders (VAE) for unsupervised clustering of music tracks from the Spotify Million Song Dataset. The project explores different VAE architectures and compares their clustering performance with baseline methods.

## Project Structure
```
VAE_Music_Clustering_Project/
├── data/
│   ├── raw/                          # Original dataset
│   ├── processed/                    # Preprocessed data and latent features
│                          
│        
├── src/                              # Source code 
├── models/                           # Trained VAE models
├── results/
│   ├── clustering_metrics.csv        # Evaluation metrics
│   └── latent_visualization/         # All plots and visualizations
└── notebooks/                  
```

## Implementation Details

### Models Implemented
1. **Basic VAE**: Standard Variational Autoencoder with 32-dimensional latent space
2. **Beta-VAE**: VAE with β=4.0 for disentangled representations
3. **Conv-VAE**: Convolutional VAE architecture (defined but not trained by default)

### Clustering Methods
1. **PCA + K-Means** (Baseline)
2. **VAE + K-Means**
3. **Beta-VAE + K-Means**
4. **VAE + Agglomerative Clustering**
5. **VAE + DBSCAN**

### Evaluation Metrics
- **Silhouette Score**: Measures cluster cohesion and separation
- **Calinski-Harabasz Index**: Ratio of between-cluster to within-cluster variance
- **Davies-Bouldin Index**: Average similarity between clusters
- **Adjusted Rand Index**: Agreement with ground truth (if available)
- **Normalized Mutual Information**: Mutual information between clusters and labels
- **Cluster Purity**: Fraction of dominant class in each cluster

## Files Execution Order

### Step 1: Setup and Download Dataset
```python
# 01_setup_and_download.py
```
Downloads Spotify Million Song Dataset from Kaggle and saves to Google Drive.

### Step 2: Data Preprocessing
```python
# 02_src_dataset.py
```
Processes raw data, extracts features, creates train/test splits, and saves to Google Drive.

### Step 3: Train VAE Models
```python
# 03_src_vae.py
```
Trains Basic VAE and Beta-VAE models, extracts latent features, saves models to Google Drive.

### Step 4: Perform Clustering
```python
# 04_src_clustering.py
```
Applies multiple clustering algorithms to latent features and baselines.

### Step 5: Evaluate Results
```python
# 05_src_evaluation.py
```
Computes all evaluation metrics and saves results to Google Drive.

### Step 6: Generate Visualizations
```python
# 06_visualization.py
```
Creates t-SNE, UMAP, and other visualizations, saves to Google Drive.

## Results

All results are saved in the `results/` folder in Google Drive:
- `clustering_metrics.csv` - Comprehensive metrics for all methods
- `latent_visualization/` - All plots including:
  - t-SNE and UMAP projections
  - Cluster distribution plots
  - Contingency matrices (if labels available)
  - Metrics comparison charts

## Key Features

✅ **Complete Google Drive Integration**: All files saved directly to Google Drive
✅ **Multiple VAE Architectures**: Basic VAE, Beta-VAE, Conv-VAE
✅ **Comprehensive Evaluation**: 6 clustering metrics implemented
✅ **Rich Visualizations**: t-SNE, UMAP, distributions, comparisons
✅ **Baseline Comparisons**: PCA + K-Means baseline included
✅ **Error-Free Code**: Comprehensive error handling throughout

## Configuration

### Adjustable Parameters

In `02_src_dataset.py`:
- `sample_size`: Number of songs to use (default: 5000)

In `03_src_vae.py`:
- `epochs`: Training epochs (default: 30)
- `latent_dim`: Latent space dimensions (default: 32)
- `beta`: Beta value for Beta-VAE (default: 4.0)

In `04_src_clustering.py`:
- `n_clusters`: Number of clusters (auto-detected from labels or 10)
- `eps`, `min_samples`: DBSCAN parameters

## Requirements

All requirements are automatically installed in the setup scripts:
- torch >= 2.0.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- umap-learn >= 0.5.3
- kagglehub

## Dataset

**Spotify Million Song Dataset**
- Source: Kaggle (notshrirang/spotify-million-song-dataset)
- Contains: Audio features, metadata, and song information
- Size: Variable (sampled for faster processing)

## Notes

- All code is designed to run in Google Colab with Google Drive integration
- Models and results are automatically saved to Google Drive
- Training time depends on dataset size and hardware (GPU recommended)
- The project structure follows the assignment requirements exactly



---

**Note**: This project implements Easy, Medium, and Hard tasks as specified in the project requirements.
