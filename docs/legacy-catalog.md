# Legacy algorithm and dataset catalog

This reference was retained from the earlier README. Availability and complexity estimates describe the earlier stack and may differ from the current browser labs. Consult each lab for its supported modes.

## Algorithm catalog

### Classification (15 algorithms)

| Algorithm | Key | Boundary Type | Complexity (Fit) | Complexity (Predict) |
|-----------|-----|---------------|------------------|---------------------|
| Logistic Regression | `logistic-regression` | Linear | O(n·d) | O(d) |
| K-Nearest Neighbors | `knn` | Instance-Based | O(1) | O(n·d) |
| Decision Tree | `decision-tree` | Tree-Based | O(n·d·log n) | O(log n) |
| SVM (RBF) | `rbf-svm` | Margin / Kernel | O(n²·d) | O(sv·d) |
| SVM (Linear) | `linear-svm` | Linear | O(n·d) | O(d) |
| SVM (Polynomial) | `poly-svm` | Margin / Kernel | O(n²·d) | O(sv·d) |
| Random Forest | `random-forest` | Tree-Based | O(k·n·d·log n) | O(k·log n) |
| Extra Trees | `extra-trees` | Tree-Based | O(k·n·d·log n) | O(k·log n) |
| AdaBoost | `adaboost` | Boosting | O(T·n·d) | O(T) |
| Gradient Boosting | `gradient-boosting` | Boosting | O(T·n·d·log n) | O(T·log n) |
| Gaussian Naive Bayes | `gaussian-nb` | Probabilistic | O(n·d) | O(d) |
| QDA | `qda` | Probabilistic | O(n·d²) | O(d²) |
| Gaussian Process | `gp-classifier` | Probabilistic | O(n³) | O(n²) |
| Perceptron | `perceptron` | Linear | O(n·d·i) | O(d) |
| MLP Classifier | `mlp` | Neural | O(n·d·h·i) | O(d·h) |

### Regression (13 algorithms)

| Algorithm | Key | Boundary Type | Complexity (Fit) |
|-----------|-----|---------------|------------------|
| Linear Regression | `linear-regression` | Linear | O(n·d²) |
| Ridge | `ridge` | Linear | O(n·d²) |
| Lasso | `lasso` | Linear | O(n·d·i) |
| Elastic Net | `elastic-net` | Linear | O(n·d·i) |
| Decision Tree Regressor | `decision-tree-regressor` | Tree-Based | O(n·d·log n) |
| Random Forest Regressor | `random-forest-regressor` | Tree-Based | O(k·n·d·log n) |
| Gradient Boosting Regressor | `gradient-boosting-regressor` | Boosting | O(T·n·d·log n) |
| SVR (Linear) | `svr-linear` | Margin / Kernel | O(n²·d) |
| SVR (RBF) | `svr-rbf` | Margin / Kernel | O(n²·d) |
| SVR (Polynomial) | `svr-poly` | Margin / Kernel | O(n²·d) |
| KNN Regressor | `knn-regressor` | Instance-Based | O(1) |
| Gaussian Process | `gaussian-process-regressor` | Probabilistic | O(n³) |
| MLP Regressor | `mlp-regressor` | Neural | O(n·d·h·i) |

### Clustering (5 algorithms)

| Algorithm | Key | Category |
|-----------|-----|----------|
| K-Means | `kmeans` | Centroid-Based |
| DBSCAN | `dbscan` | Density-Based |
| Agglomerative | `agglomerative` | Hierarchical |
| Gaussian Mixture | `gmm` | Distribution-Based |
| Spectral | `spectral` | Graph-Based |

### Dimensionality Reduction (5 algorithms)

| Algorithm | Key | Category |
|-----------|-----|----------|
| PCA | `pca` | Linear |
| t-SNE | `tsne` | Manifold |
| UMAP | `umap` | Manifold |
| Isomap | `isomap` | Manifold |
| LDA | `lda` | Linear |

---

## Dataset catalog

### Synthetic (9)

| Dataset | Description | Classes | Best For |
|---------|-------------|---------|----------|
| `blobs` | Gaussian blobs | 2 | Linear classifiers |
| `blobs-3class` | Gaussian blobs | 3 | Multi-class |
| `blobs-4class` | Gaussian blobs | 4 | Multi-class |
| `moons` | Interleaving half circles | 2 | Nonlinear boundaries |
| `circles` | Concentric circles | 2 | Kernel methods |
| `spirals` | Spiral patterns | 2 | Complex nonlinear |
| `xor` | XOR distribution | 2 | Tree/kernel methods |
| `linearly-separable` | Linearly separable | 2 | Baseline linear |
| `checkerboard` | Checkerboard pattern | 2 | Piecewise boundaries |

### Classification, real-world (11)

| Dataset | Features | Classes | Category | Source |
|---------|----------|---------|----------|--------|
| `iris` | petal length, petal width | 3 | General | sklearn |
| `iris-full` | 4 features | 3 | General | sklearn |
| `wine` | alcohol, proline | 3 | General | sklearn |
| `wine-full` | 13 features | 3 | General | sklearn |
| `breast-cancer` | radius, texture | 2 | Healthcare | sklearn |
| `breast-cancer-full` | 30 features | 2 | Healthcare | sklearn |
| `digits-2d` | PCA-projected | 10 | General | sklearn |
| `digits-full` | 64 pixel features | 10 | General | sklearn |
| `titanic` | age, fare, sex, class | 2 | General | Kaggle |
| `penguins` | bill length, flipper | 3 | General | Kaggle |
| `heart-disease` | age, chol, HR | 2 | Healthcare | Kaggle |

### Classification, extended (3)

| Dataset | Features | Classes | Category | Source |
|---------|----------|---------|----------|--------|
| `adult-income` | age, education, hours | 2 | Finance | Kaggle |
| `mushroom` | cap, gill, stem | 2 | General | Kaggle |
| `wine-quality` | acidity, alcohol | 2 | General | Kaggle |

### Regression (8)

| Dataset | Features | Category | Source |
|---------|----------|----------|--------|
| `california-housing` | income, age | Housing | sklearn |
| `california-housing-full` | 8 features | Housing | sklearn |
| `california-housing-kaggle` | 4 features | Kaggle | Kaggle |
| `diabetes` | BMI, S5 | Healthcare | sklearn |
| `diabetes-full` | 10 features | Healthcare | sklearn |
| `diabetes-kaggle` | glucose, BMI, age | Healthcare | Kaggle |
| `insurance` | age, BMI, smoker | Finance | Kaggle |
| `concrete` | cement, water, age | Housing | Kaggle |

### Clustering (3)

| Dataset | Features | Clusters | Category | Source |
|---------|----------|----------|----------|--------|
| `mall-customers` | income, spending | 4 | Business | Kaggle |
| `wholesale-customers` | fresh, milk, grocery | 4 | Business | Kaggle |
| `seeds` | area, perimeter, compactness | 3 | General | Kaggle |

### Regression-Specific (1)

| Dataset | Description |
|---------|-------------|
| `sine` | sin(x) · cos(y) surface |

### Data Generators (7)

| Generator | Description |
|-----------|-------------|
| `spiral` | Interleaving spiral arms |
| `xor` | XOR pattern distribution |
| `gaussian` | Gaussian blob clusters |
| `moons` | Interleaving half circles |
| `circles` | Concentric circles |
| `linearly-separable` | Linearly separable |
| `swiss-roll` | Rolled manifold |

### Custom data

- CSV upload: drag and drop any CSV, map columns to features/target
- Custom points: click on canvas to place points with class labels
- Data Generator Studio: generate datasets with configurable parameters

---
