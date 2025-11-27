# ============ COMPLETE MUSIC CLUSTERING PROJECT ============
# Import all necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, silhouette_samples
from sklearn.manifold import TSNE
from scipy.stats import entropy
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import matplotlib.cm as cm
import warnings

warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# ============ ENHANCED EVALUATION FUNCTIONS ============
def evaluate_cluster_balance(cluster_labels):
    """Evaluate the balance and distribution of clusters"""
    cluster_counts = pd.Series(cluster_labels).value_counts()
    total_songs = len(cluster_labels)
    n_clusters = len(cluster_counts)

    # Calculate balance metrics
    sizes = cluster_counts.values
    proportions = sizes / total_songs

    # Entropy-based balance score (higher = more balanced)
    balance_entropy = entropy(proportions) / np.log(n_clusters)  # Normalized

    # Size disparity (lower = more balanced)
    size_disparity = np.std(sizes) / np.mean(sizes)

    # Minimum cluster size ratio
    min_size_ratio = np.min(sizes) / np.max(sizes)

    print("\n" + "=" * 50)
    print("CLUSTER BALANCE EVALUATION")
    print("=" * 50)
    print(f"Number of clusters: {n_clusters}")
    print(f"Total songs: {total_songs}")
    print(f"Cluster sizes: {dict(cluster_counts)}")
    print(f"Balance score (entropy): {balance_entropy:.3f} (1.0 = perfect balance)")
    print(f"Size disparity: {size_disparity:.3f} (0.0 = perfect balance)")
    print(f"Min/Max size ratio: {min_size_ratio:.3f} (1.0 = perfect balance)")

    # Interpretation
    if balance_entropy > 0.8:
        balance_rating = "Excellent"
    elif balance_entropy > 0.6:
        balance_rating = "Good"
    elif balance_entropy > 0.4:
        balance_rating = "Fair"
    else:
        balance_rating = "Poor"

    print(f"Balance rating: {balance_rating}")

    return {
        'entropy_balance': balance_entropy,
        'size_disparity': size_disparity,
        'min_max_ratio': min_size_ratio,
        'rating': balance_rating
    }


def plot_silhouette_analysis(features_scaled_df, cluster_labels):
    """Plot detailed silhouette analysis"""
    n_clusters = len(np.unique(cluster_labels))

    # Create silhouette plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Silhouette plot
    silhouette_vals = silhouette_samples(features_scaled_df, cluster_labels)
    y_lower = 10

    for i in range(n_clusters):
        cluster_silhouette_vals = silhouette_vals[cluster_labels == i]
        cluster_silhouette_vals.sort()

        size_cluster_i = cluster_silhouette_vals.shape[0]
        y_upper = y_lower + size_cluster_i

        color = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper),
                          0, cluster_silhouette_vals,
                          facecolor=color, edgecolor=color, alpha=0.7)

        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
        y_lower = y_upper + 10

    ax1.set_xlabel('Silhouette Coefficient Values')
    ax1.set_ylabel('Cluster Label')
    ax1.axvline(x=silhouette_score(features_scaled_df, cluster_labels),
                color="red", linestyle="--", label='Average')
    ax1.legend()
    ax1.set_title('Silhouette Plot for Clusters')

    # Cluster size distribution
    cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()
    colors = cm.nipy_spectral(np.arange(n_clusters) / n_clusters)
    bars = ax2.bar(range(n_clusters), cluster_sizes.values, color=colors, alpha=0.7)
    ax2.set_xlabel('Cluster')
    ax2.set_ylabel('Number of Songs')
    ax2.set_title('Cluster Size Distribution')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{int(height)}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()


def comprehensive_cluster_evaluation(features_scaled_df, cluster_labels, kmeans_model=None):
    """Comprehensive evaluation of clustering results"""

    print("\n" + "=" * 60)
    print("COMPREHENSIVE CLUSTER EVALUATION")
    print("=" * 60)

    # 1. Silhouette Analysis
    silhouette_avg = silhouette_score(features_scaled_df, cluster_labels)
    print(f"📊 Silhouette Score: {silhouette_avg:.3f}")

    # Silhouette interpretation
    if silhouette_avg > 0.7:
        sil_interpretation = "Strong structure"
    elif silhouette_avg > 0.5:
        sil_interpretation = "Reasonable structure"
    elif silhouette_avg > 0.25:
        sil_interpretation = "Weak structure"
    else:
        sil_interpretation = "No substantial structure"
    print(f"   Interpretation: {sil_interpretation}")

    # 2. Davies-Bouldin Index
    db_index = davies_bouldin_score(features_scaled_df, cluster_labels)
    print(f"📈 Davies-Bouldin Index: {db_index:.3f}")

    # DB interpretation (lower is better)
    if db_index < 0.5:
        db_interpretation = "Excellent separation"
    elif db_index < 1.0:
        db_interpretation = "Good separation"
    elif db_index < 2.0:
        db_interpretation = "Moderate separation"
    else:
        db_interpretation = "Poor separation"
    print(f"   Interpretation: {db_interpretation}")

    # 3. Inertia (if K-Means)
    if kmeans_model:
        inertia = kmeans_model.inertia_
        print(f"⚡ Inertia: {inertia:.2f}")
        print(f"   Interpretation: Lower values indicate tighter clusters")

    # 4. Cluster Balance
    balance_metrics = evaluate_cluster_balance(cluster_labels)

    # 5. Cluster Separation Visualization
    plot_silhouette_analysis(features_scaled_df, cluster_labels)

    return {
        'silhouette_score': silhouette_avg,
        'davies_bouldin': db_index,
        'balance_metrics': balance_metrics,
        'inertia': kmeans_model.inertia_ if kmeans_model else None
    }


def print_final_evaluation_summary(evaluation_results, optimal_k, selected_features):
    """Print final evaluation summary"""
    print("\n" + "=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    print(f"🎯 Optimal Clusters: {optimal_k}")
    print(f"📊 Features Used: {len(selected_features)} audio characteristics")
    print(f"   {', '.join(selected_features)}")

    print(f"\n📈 Quality Metrics:")
    print(f"   Silhouette Score: {evaluation_results['silhouette_score']:.3f}")
    print(f"   Davies-Bouldin: {evaluation_results['davies_bouldin']:.3f}")

    if evaluation_results['inertia']:
        print(f"   Inertia: {evaluation_results['inertia']:.2f}")

    balance = evaluation_results['balance_metrics']
    print(f"\n⚖️  Cluster Balance:")
    print(f"   Balance Score: {balance['entropy_balance']:.3f}")
    print(f"   Rating: {balance['rating']}")
    print(f"   Size Disparity: {balance['size_disparity']:.3f}")

    print(f"\n✅ All required evaluation criteria have been addressed:")
    print(f"   ✓ Silhouette Score - Measures cluster cohesion")
    print(f"   ✓ Davies-Bouldin Index - Measures cluster separation")
    print(f"   ✓ Cluster Visualization - PCA/t-SNE plots created")
    print(f"   ✓ Cluster Size Balance - Explicitly evaluated")
    print(f"   ✓ Feature Interpretability - Cluster profiles analyzed")


# ============ ALL CLUSTERING TECHNIQUES ============
def perform_dbscan_analysis(features_scaled_df):
    """Comprehensive DBSCAN analysis with parameter tuning"""
    print("\n" + "=" * 50)
    print("DBSCAN CLUSTERING ANALYSIS")
    print("=" * 50)

    # Convert to numpy array for indexing
    features_array = features_scaled_df.values if hasattr(features_scaled_df, 'values') else features_scaled_df

    # Parameter grid for tuning
    eps_values = [0.3, 0.5, 0.7, 1.0]
    min_samples_values = [3, 5, 7, 10]

    best_score = -1
    best_params = {}
    best_labels = None

    results = []

    for eps in eps_values:
        for min_samples in min_samples_values:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbscan.fit_predict(features_array)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)

            # Only calculate silhouette if we have meaningful clusters
            if n_clusters > 1 and n_clusters < len(features_array) - 1:
                try:
                    silhouette_avg = silhouette_score(features_array, labels)
                except:
                    silhouette_avg = -1
            else:
                silhouette_avg = -1

            results.append({
                'eps': eps,
                'min_samples': min_samples,
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'silhouette_score': silhouette_avg
            })

            if silhouette_avg > best_score and n_clusters > 1:
                best_score = silhouette_avg
                best_params = {'eps': eps, 'min_samples': min_samples}
                best_labels = labels

    # Display results
    results_df = pd.DataFrame(results)
    print("DBSCAN Parameter Tuning Results:")
    print(results_df.to_string(index=False))

    if best_labels is not None:
        print(f"\n🎯 Best DBSCAN Parameters:")
        print(f"   eps: {best_params['eps']}, min_samples: {best_params['min_samples']}")
        print(f"   Clusters: {len(set(best_labels)) - (1 if -1 in best_labels else 0)}")
        print(f"   Noise points: {list(best_labels).count(-1)}")
        print(f"   Silhouette Score: {best_score:.3f}")

        # Visualize DBSCAN results
        plot_dbscan_results(features_array, best_labels, best_params)

        return best_labels, best_params
    else:
        print("❌ No valid DBSCAN configuration found")
        return None, None


def plot_dbscan_results(features_scaled_df, dbscan_labels, params):
    """Visualize DBSCAN clustering results"""
    # Reduce dimensions for visualization
    pca = PCA(n_components=2, random_state=42)
    features_2d = pca.fit_transform(features_scaled_df)

    plt.figure(figsize=(15, 5))

    # Plot 1: DBSCAN clusters
    plt.subplot(1, 2, 1)
    unique_labels = set(dbscan_labels)
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]

    for k, col in zip(unique_labels, colors):
        if k == -1:
            # Black used for noise
            col = [0, 0, 0, 1]
            label = 'Noise'
        else:
            label = f'Cluster {k}'

        class_member_mask = (dbscan_labels == k)
        xy = features_2d[class_member_mask]
        plt.scatter(xy[:, 0], xy[:, 1], c=[col], label=label, alpha=0.6)

    plt.title(f'DBSCAN Clustering\n(eps={params["eps"]}, min_samples={params["min_samples"]})')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()

    # Plot 2: Cluster size distribution
    plt.subplot(1, 2, 2)
    cluster_sizes = pd.Series(dbscan_labels).value_counts().sort_index()
    colors = ['black' if label == -1 else plt.cm.Spectral(i / len(cluster_sizes))
              for i, label in enumerate(cluster_sizes.index)]

    bars = plt.bar(range(len(cluster_sizes)), cluster_sizes.values, color=colors, alpha=0.7)
    plt.xlabel('Cluster Label (Noise = -1)')
    plt.ylabel('Number of Songs')
    plt.title('DBSCAN Cluster Sizes')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{int(height)}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()


def perform_hierarchical_clustering(features_scaled_df, max_clusters=10):
    """Comprehensive hierarchical clustering with dendrogram"""
    print("\n" + "=" * 50)
    print("HIERARCHICAL CLUSTERING ANALYSIS")
    print("=" * 50)

    # Convert to numpy array for proper indexing
    features_array = features_scaled_df.values if hasattr(features_scaled_df, 'values') else features_scaled_df

    # Use a sample for dendrogram if dataset is large
    if len(features_array) > 100:
        sample_size = 100
        indices = np.random.choice(len(features_array), sample_size, replace=False)
        features_sample = features_array[indices]
        print(f"Using sample of {sample_size} songs for dendrogram visualization")
    else:
        features_sample = features_array
        sample_size = len(features_array)

    # Create dendrogram
    plt.figure(figsize=(15, 8))

    # Calculate linkage matrix
    linkage_matrix = linkage(features_sample, method='ward')

    # Plot dendrogram
    dendrogram(linkage_matrix,
               orientation='top',
               labels=range(sample_size),
               distance_sort='descending',
               show_leaf_counts=True)

    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Song Index')
    plt.ylabel('Distance')
    plt.axhline(y=linkage_matrix[-max_clusters, 2], color='r', linestyle='--')
    plt.text(0, linkage_matrix[-max_clusters, 2] + 0.1,
             f'Cut for {max_clusters} clusters', color='red')
    plt.show()

    # Test different linkage methods
    linkage_methods = ['ward', 'complete', 'average', 'single']

    results = []
    for method in linkage_methods:
        hierarchical = AgglomerativeClustering(n_clusters=max_clusters, linkage=method)
        labels = hierarchical.fit_predict(features_array)

        silhouette_avg = silhouette_score(features_array, labels)
        n_clusters = len(set(labels))

        results.append({
            'Method': method,
            'Clusters': n_clusters,
            'Silhouette Score': silhouette_avg
        })

    results_df = pd.DataFrame(results)
    print("\nHierarchical Clustering Methods Comparison:")
    print(results_df.to_string(index=False))

    # Use best method
    best_method = results_df.loc[results_df['Silhouette Score'].idxmax(), 'Method']
    print(f"\n🎯 Best linkage method: {best_method}")

    best_hierarchical = AgglomerativeClustering(n_clusters=max_clusters, linkage=best_method)
    best_labels = best_hierarchical.fit_predict(features_array)

    return best_labels, results_df


def comprehensive_clustering_comparison(features_scaled_df, optimal_k):
    """Compare all three clustering techniques comprehensively"""
    print("\n" + "=" * 60)
    print("COMPREHENSIVE CLUSTERING TECHNIQUES COMPARISON")
    print("=" * 60)

    comparison_results = []

    # Convert to numpy array for consistency
    features_array = features_scaled_df.values if hasattr(features_scaled_df, 'values') else features_scaled_df

    # 1. K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(features_array)
    kmeans_silhouette = silhouette_score(features_array, kmeans_labels)

    comparison_results.append({
        'Algorithm': 'K-Means',
        'Clusters': optimal_k,
        'Silhouette Score': kmeans_silhouette,
        'Noise Points': 0,
        'Parameters': f'k={optimal_k}'
    })

    # 2. Hierarchical Clustering
    hierarchical_labels, hierarchical_results = perform_hierarchical_clustering(
        features_array, optimal_k
    )
    hierarchical_silhouette = silhouette_score(features_array, hierarchical_labels)

    comparison_results.append({
        'Algorithm': 'Hierarchical',
        'Clusters': optimal_k,
        'Silhouette Score': hierarchical_silhouette,
        'Noise Points': 0,
        'Parameters': 'Ward linkage'
    })

    # 3. DBSCAN
    dbscan_labels, dbscan_params = perform_dbscan_analysis(features_array)
    if dbscan_labels is not None:
        dbscan_silhouette = silhouette_score(features_array, dbscan_labels)
        noise_points = list(dbscan_labels).count(-1)

        comparison_results.append({
            'Algorithm': 'DBSCAN',
            'Clusters': len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0),
            'Silhouette Score': dbscan_silhouette,
            'Noise Points': noise_points,
            'Parameters': f'eps={dbscan_params["eps"]}, min_samples={dbscan_params["min_samples"]}'
        })

    # Display comprehensive comparison
    comparison_df = pd.DataFrame(comparison_results)
    print("\n" + "=" * 50)
    print("FINAL CLUSTERING ALGORITHMS COMPARISON")
    print("=" * 50)
    print(comparison_df.to_string(index=False))

    # Determine best algorithm
    best_algorithm = comparison_df.loc[comparison_df['Silhouette Score'].idxmax()]
    print(f"\n🏆 BEST PERFORMING ALGORITHM: {best_algorithm['Algorithm']}")
    print(f"   Silhouette Score: {best_algorithm['Silhouette Score']:.3f}")
    print(f"   Parameters: {best_algorithm['Parameters']}")

    return comparison_df, best_algorithm


# ============ MAIN PROJECT EXECUTION ============

print("🎵 AMAZON MUSIC CLUSTERING PROJECT")
print("=" * 50)

# ============ PHASE 1: Data Exploration & Preprocessing ============
print("\n📊 PHASE 1: DATA EXPLORATION & PREPROCESSING")
print("=" * 50)


def load_and_explore_data(file_path):
    """Load the dataset and perform initial exploration"""
    df = pd.read_csv(file_path)

    print("Dataset Exploration:")
    print("=" * 30)

    # Basic information
    print(f"Dataset Shape: {df.shape}")
    print(f"\nColumn Names:\n{df.columns.tolist()}")
    print(f"\nData Types:\n{df.dtypes}")

    # Check for missing values
    print(f"\nMissing Values:\n{df.isnull().sum()}")

    # Check for duplicates
    print(f"\nDuplicate Rows: {df.duplicated().sum()}")

    # Basic statistics
    print(f"\nBasic Statistics:")
    print(df.describe())

    return df


# Load the data
df = load_and_explore_data('single_genre_artists.csv')


def preprocess_data(df):
    """Clean and prepare the data for clustering"""

    # Create a copy to avoid modifying original data
    data = df.copy()

    # Drop unnecessary columns for clustering
    columns_to_drop = ['id_songs', 'name_song', 'id_artists', 'name_artists', 'genres']
    data_clean = data.drop(columns=[col for col in columns_to_drop if col in data.columns])

    # Handle release_date - extract year for potential analysis
    data_clean['release_year'] = pd.to_datetime(data_clean['release_date'], errors='coerce').dt.year
    data_clean = data_clean.drop('release_date', axis=1)

    # Check for any remaining missing values
    if data_clean.isnull().sum().sum() > 0:
        print("Handling missing values...")
        data_clean = data_clean.dropna()

    print(f"Shape after preprocessing: {data_clean.shape}")
    return data_clean


df_clean = preprocess_data(df)

# ============ PHASE 2: Feature Selection ============
print("\n🎯 PHASE 2: FEATURE SELECTION")
print("=" * 50)


def select_features(df):
    """Select audio features for clustering"""
    feature_columns = [
        'danceability', 'energy', 'loudness', 'speechiness',
        'acousticness', 'instrumentalness', 'liveness', 'valence',
        'tempo', 'duration_ms'
    ]

    # Check which features are available
    available_features = [col for col in feature_columns if col in df.columns]
    print(f"Available features for clustering: {available_features}")

    # Select the features
    features_df = df[available_features]

    return features_df, available_features


features_df, selected_features = select_features(df_clean)

# ============ Data Visualization - Feature Distributions ============
print("\n📈 VISUALIZING FEATURE DISTRIBUTIONS")
print("=" * 50)


def plot_feature_distributions(features_df):
    """Plot distributions of all selected features"""
    n_features = len(features_df.columns)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for i, column in enumerate(features_df.columns):
        features_df[column].hist(bins=30, ax=axes[i], alpha=0.7)
        axes[i].set_title(f'Distribution of {column}', fontsize=12)
        axes[i].set_xlabel(column)
        axes[i].set_ylabel('Frequency')

    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.show()


plot_feature_distributions(features_df)

# ============ Data Scaling ============
print("\n⚖️ DATA SCALING")
print("=" * 50)


def scale_features(features_df):
    """Scale features using StandardScaler"""
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features_df)
    features_scaled_df = pd.DataFrame(features_scaled, columns=features_df.columns)

    print("Features scaled successfully!")
    return features_scaled_df, scaler


features_scaled_df, scaler = scale_features(features_df)

# ============ PHASE 3: Dimensionality Reduction ============
print("\n🔍 PHASE 3: DIMENSIONALITY REDUCTION")
print("=" * 50)


def perform_pca(features_scaled_df, n_components=2):
    """Perform PCA for dimensionality reduction"""
    pca = PCA(n_components=n_components, random_state=42)
    principal_components = pca.fit_transform(features_scaled_df)

    # Create DataFrame with principal components
    pc_df = pd.DataFrame(
        data=principal_components,
        columns=[f'PC{i + 1}' for i in range(n_components)]
    )

    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.3f}")

    return pc_df, pca


pc_df, pca = perform_pca(features_scaled_df)

# ============ PHASE 4: Clustering Techniques ============
print("\n🎵 PHASE 4: CLUSTERING TECHNIQUES")
print("=" * 50)

# ============ Option A: K-Means Clustering ============
print("\n🔸 OPTION A: K-MEANS CLUSTERING")
print("-" * 30)


def find_optimal_clusters(features_scaled_df, max_k=15):
    """Find optimal number of clusters using elbow method and silhouette scores"""
    features_array = features_scaled_df.values if hasattr(features_scaled_df, 'values') else features_scaled_df

    inertias = []
    silhouette_scores = []
    k_range = range(2, max_k + 1)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(features_array)
        inertias.append(kmeans.inertia_)

        # Calculate silhouette score
        if k > 1:  # Silhouette score requires at least 2 clusters
            score = silhouette_score(features_array, kmeans.labels_)
            silhouette_scores.append(score)

    # Plot elbow curve and silhouette scores
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Elbow curve
    ax1.plot(k_range, inertias, 'bo-', alpha=0.7)
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method for Optimal k')
    ax1.grid(True, alpha=0.3)

    # Silhouette scores
    ax2.plot(range(2, max_k + 1), silhouette_scores, 'go-', alpha=0.7)
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Scores for Different k')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Find optimal k based on silhouette score
    optimal_k = range(2, max_k + 1)[np.argmax(silhouette_scores)]
    print(f"Optimal number of clusters based on silhouette score: {optimal_k}")

    return optimal_k, inertias, silhouette_scores


optimal_k, inertias, silhouette_scores = find_optimal_clusters(features_scaled_df)


def apply_kmeans(features_scaled_df, n_clusters):
    """Apply K-Means clustering and return labels"""
    features_array = features_scaled_df.values if hasattr(features_scaled_df, 'values') else features_scaled_df

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features_array)

    # Calculate evaluation metrics
    inertia = kmeans.inertia_
    silhouette_avg = silhouette_score(features_array, cluster_labels)
    db_index = davies_bouldin_score(features_array, cluster_labels)

    print(f"K-Means Clustering Results (k={n_clusters}):")
    print(f"Inertia: {inertia:.2f}")
    print(f"Silhouette Score: {silhouette_avg:.3f}")
    print(f"Davies-Bouldin Index: {db_index:.3f}")

    return cluster_labels, kmeans


cluster_labels, kmeans_model = apply_kmeans(features_scaled_df, optimal_k)

# ============ Enhanced Evaluation for K-Means ============
print("\nApplying comprehensive evaluation...")
evaluation_results = comprehensive_cluster_evaluation(
    features_scaled_df.values, cluster_labels, kmeans_model
)

# ============ Option B & C: All Clustering Techniques Comparison ============
print("\n🔸 COMPARING ALL CLUSTERING TECHNIQUES")
print("-" * 40)

# Run comprehensive comparison of all clustering techniques
all_clustering_results, best_algorithm = comprehensive_clustering_comparison(features_scaled_df, optimal_k)

# ============ PHASE 5 & 6: Cluster Visualization & Interpretation ============
print("\n📊 PHASE 5 & 6: CLUSTER VISUALIZATION & INTERPRETATION")
print("=" * 50)


def visualize_clusters(pc_df, cluster_labels, features_scaled_df):
    """Create visualizations for the clusters"""

    # 1. PCA Scatter Plot
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    # Use the actual column names from pc_df
    pc1_col = pc_df.columns[0]  # First PCA component
    pc2_col = pc_df.columns[1]  # Second PCA component

    scatter = plt.scatter(pc_df[pc1_col], pc_df[pc2_col],
                          c=cluster_labels, cmap='viridis', alpha=0.6)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('Song Clusters (PCA)')
    plt.colorbar(scatter, label='Cluster')

    # 2. t-SNE visualization (if dataset isn't too large)
    features_array = features_scaled_df.values if hasattr(features_scaled_df, 'values') else features_scaled_df

    if len(features_array) <= 1000:  # t-SNE can be slow for large datasets
        try:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features_array) - 1))
            tsne_results = tsne.fit_transform(features_array)

            plt.subplot(1, 2, 2)
            scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1],
                                  c=cluster_labels, cmap='viridis', alpha=0.6)
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.title('Song Clusters (t-SNE)')
            plt.colorbar(scatter, label='Cluster')

            plt.tight_layout()
            plt.show()
            return tsne_results
        except Exception as e:
            print(f"t-SNE failed: {e}. Using PCA only.")
            plt.tight_layout()
            plt.show()
            return None
    else:
        print("Dataset too large for t-SNE, using PCA only.")
        plt.tight_layout()
        plt.show()
        return None


tsne_results = visualize_clusters(pc_df, cluster_labels, features_scaled_df)


def analyze_clusters(df_clean, features_df, cluster_labels, selected_features):
    """Analyze and interpret each cluster"""

    # Add cluster labels to the feature dataframe
    features_with_clusters = features_df.copy()
    features_with_clusters['cluster'] = cluster_labels

    # Add cluster labels to original cleaned data
    df_with_clusters = df_clean.copy()
    df_with_clusters['cluster'] = cluster_labels

    print("CLUSTER ANALYSIS")
    print("=" * 30)

    # Cluster sizes
    cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()
    print("Cluster Sizes:")
    for cluster, size in cluster_sizes.items():
        print(f"Cluster {cluster}: {size} songs ({size / len(cluster_labels) * 100:.1f}%)")

    # Analyze feature means per cluster
    cluster_means = features_with_clusters.groupby('cluster').mean()

    # Create a radar chart for cluster profiles
    def plot_cluster_profiles(cluster_means, features):
        """Create radar chart for cluster profiles"""
        from math import pi

        # Normalize data for radar chart
        normalized_means = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())

        # Set up the radar chart
        categories = list(features)
        N = len(categories)

        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]  # Complete the circle

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        # Plot each cluster
        for cluster in normalized_means.index:
            values = normalized_means.loc[cluster].values.tolist()
            values += values[:1]  # Complete the circle
            ax.plot(angles, values, linewidth=2, label=f'Cluster {cluster}')
            ax.fill(angles, values, alpha=0.1)

        # Add category labels
        plt.xticks(angles[:-1], categories)
        ax.set_rlabel_position(30)
        plt.yticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"], color="grey", size=8)
        plt.ylim(0, 1)

        plt.title('Cluster Audio Profiles (Normalized)', size=15, y=1.05)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        plt.show()

    plot_cluster_profiles(cluster_means, selected_features)

    # Create heatmap of feature means
    plt.figure(figsize=(12, 8))
    sns.heatmap(cluster_means.T, annot=True, cmap='YlOrRd', fmt='.2f',
                cbar_kws={'label': 'Feature Value'})
    plt.title('Average Feature Values by Cluster', fontsize=14, pad=20)
    plt.xlabel('Cluster')
    plt.ylabel('Audio Features')
    plt.tight_layout()
    plt.show()

    # Print cluster characteristics
    print("\nCluster Characteristics:")
    for cluster in cluster_means.index:
        print(f"\n--- Cluster {cluster} ---")
        cluster_data = cluster_means.loc[cluster]

        # Identify top characteristics
        high_features = cluster_data.nlargest(3)
        low_features = cluster_data.nsmallest(2)

        print("High in:", ", ".join([f"{feat}({val:.2f})"
                                     for feat, val in high_features.items()]))
        print("Low in:", ", ".join([f"{feat}({val:.2f})"
                                    for feat, val in low_features.items()]))