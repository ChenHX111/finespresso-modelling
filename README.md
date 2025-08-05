# Financial News Optimization Repository

This repository adapts the AutoGeTS methodology for financial news price movement prediction. It implements synthetic data optimization strategies to improve binary classification performance for financial news analysis.

## Repository Structure

```
FinancialNewsOptimization/
├── Benchmark/                              # Baseline model training
│   └── Benchmark_M0.ipynb                 # Establishes baseline performance
├── Data/                                  # Processed data and embeddings
│   ├── Train_PCA_Financial_withPred.pkl   # PCA embeddings with predictions
│   └── Train_PCA_Financial_withPred.csv   # PCA embeddings (CSV format)
├── Models_and_Performances/               # Trained models and results
│   ├── Benchmark_M0_*_Classdf.pkl        # Classification reports
│   ├── Benchmark_M0_vectorizer.pkl       # TF-IDF vectorizer
│   ├── Benchmark_M0_pca.pkl             # PCA model
│   └── Benchmark_M0_summary_results.csv  # Performance summary
├── Synthetic_Data/                        # Generated synthetic data
│   ├── financial_news_synthesis_*.csv    # Synthetic news samples
│   └── README.md                         # Data format documentation
└── Topic_Experiments/                     # Optimization strategies
    ├── Naive_SW_Financial_Retraining.ipynb    # Naive sliding window
    ├── Hierarchical_SW_Financial_Retraining.ipynb  # Hierarchical approach
    └── NSGA_II_Financial_Optimization.ipynb        # Genetic algorithm
```

## Key Adaptations from AutoGeTS

### 1. **Problem Domain**
- **Original**: Multi-class IT support ticket classification
- **Adapted**: Binary financial news price movement prediction (UP/DOWN)

### 2. **Model Architecture**
- **Original**: CatBoost with text + categorical features
- **Adapted**: RandomForest with TF-IDF features

### 3. **Optimization Objectives**
- **Original**: Dual objectives (Overall Accuracy + Topic-specific Recall)
- **Adapted**: Single objective (Accuracy only)

### 4. **Data Structure**
- **Original**: IT support tickets with topic categories
- **Adapted**: Financial news with event categories

### 5. **Training Strategy**
- **Original**: Single model per topic + all-topics model
- **Adapted**: Single model per event + all-events model

## Quick Start

### 1. Establish Baseline
```bash
jupyter notebook Benchmark/Benchmark_M0.ipynb
```
This notebook:
- Loads financial news data from `/Users/chenhaoxue/Desktop/predictivelabs/finespresso-modelling-main/data/all_price_moves_old.csv`
- Trains baseline RandomForest models (event-specific + all-events)
- Creates PCA embeddings for synthetic data search
- Saves baseline performance metrics

### 2. Generate Synthetic Data
```bash
jupyter notebook /Users/chenhaoxue/Desktop/predictivelabs/data_augmentation_notebook.ipynb
```
Move generated synthetic data to `./Synthetic_Data/` directory.

### 3. Run Optimization Experiments
```bash
# Naive Sliding Window
jupyter notebook Topic_Experiments/Naive_SW_Financial_Retraining.ipynb

# Hierarchical Sliding Window (when implemented)
jupyter notebook Topic_Experiments/Hierarchical_SW_Financial_Retraining.ipynb

# NSGA-II Genetic Algorithm (when implemented)
jupyter notebook Topic_Experiments/NSGA_II_Financial_Optimization.ipynb
```

## Methodology

### Baseline Establishment (Benchmark_M0)
1. **Data Preparation**: Load and clean financial news data
2. **Feature Engineering**: Create TF-IDF features from news text
3. **Model Training**: Train RandomForest classifiers for each event type
4. **PCA Embedding**: Create low-dimensional representations for search
5. **Performance Evaluation**: Establish baseline accuracy metrics

### Synthetic Data Search Strategies

#### 1. Naive Sliding Window
- Divides PCA space into grid segments
- Identifies poorly performing regions (incorrectly predicted samples)
- Adds synthetic data from those regions to training set
- Retrains model and evaluates improvement

#### 2. Hierarchical Sliding Window (To Be Implemented)
- Multi-level refinement of search space
- Focuses on promising regions identified in previous levels
- More efficient than naive approach for large search spaces

#### 3. NSGA-II Genetic Algorithm (To Be Implemented)
- Population-based optimization using genetic algorithms
- Evolves combinations of synthetic data samples
- Single-objective optimization (accuracy)

### Evaluation Metrics
- **Primary**: Classification Accuracy
- **Secondary**: Precision, Recall, F1-Score
- **Analysis**: Per-event performance breakdown

## Event Categories

The system handles the following financial event types:
- `clinical_study`
- `conference_call_webinar`
- `earnings_releases_and_operating_results`
- `financial_results`
- `management_changes`
- And 50+ additional event categories

## Dependencies

- pandas
- numpy
- scikit-learn
- matplotlib
- tqdm
- pickle
- psutil

## Results Structure

### Benchmark Results
- `./Models_and_Performances/Benchmark_M0_summary_results.csv`: Performance summary
- Individual event classification reports in pickle format

### Optimization Results
- `./Topic_Experiments/*/NSW_*_results.csv`: Detailed segment analysis
- Performance plots showing improvement over baseline
- Best performing synthetic data combinations

## Integration with Original Pipeline

This repository is designed to work with your existing financial news pipeline:

1. **Data Source**: Uses data from `/Users/chenhaoxue/Desktop/predictivelabs/finespresso-modelling-main/data/all_price_moves_old.csv`
2. **Synthetic Data**: Integrates with `/Users/chenhaoxue/Desktop/predictivelabs/data_augmentation_notebook.ipynb`
3. **Model Compatibility**: Maintains same binary classification approach as `exact_replication_binary_classifier_fixed.ipynb`

## Next Steps

1. **Run Benchmark**: Execute `Benchmark_M0.ipynb` to establish baseline
2. **Generate Synthetic Data**: Use existing data augmentation pipeline
3. **Test Optimization**: Run `Naive_SW_Financial_Retraining.ipynb`
4. **Implement Remaining Strategies**: Add Hierarchical and NSGA-II approaches
5. **Compare Results**: Analyze improvement over baseline performance

## Differences from AutoGeTS

| Aspect | AutoGeTS | This Repository |
|--------|----------|-----------------|
| Domain | IT Support Tickets | Financial News |
| Classification | Multi-class (15 topics) | Binary (UP/DOWN) |
| Model | CatBoost | RandomForest |
| Features | Text + Categorical | TF-IDF |
| Objectives | Accuracy + Topic Recall | Accuracy Only |
| Optimization | Pareto Front | Single Best |

This adaptation maintains the core optimization methodology while adjusting for the specific requirements of financial news classification.