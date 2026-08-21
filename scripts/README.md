# Uber Eats Operational & Customer Intelligence --- 7-Day ML Capstone

## Project Overview

This is a 7-day end-to-end Machine Learning and Data Analytics capstone
based on an Uber Eats-style food-delivery marketplace.

The project combines data preparation, exploratory analysis,
unsupervised learning, NLP, supervised regression, time-series
forecasting, end-to-end ML integration, business interpretation, Git
workflow, and final presentation.

### Overall Learning Journey

``` text
Day 1: Data Generation + Prompt Engineering + Git
        ↓
Day 2: Unsupervised ML — Customer / Restaurant Segmentation
        ↓
Day 3: NLP — Customer Feedback & Sentiment Analysis
        ↓
Day 4: Supervised ML — Delivery Time / Tip Prediction
        ↓
Day 5: Time Series — Hourly Demand Forecasting
        ↓
Day 6: End-to-End ML Pipeline + Business Insights
        ↓
Day 7: Finalization + Git + ML Presentation
```

------------------------------------------------------------------------

# Business Problem

A food-delivery marketplace needs to understand:

-   customer behavior,
-   restaurant performance,
-   customer feedback,
-   delivery operations,
-   and future order demand.

The project answers four major questions:

1.  Which customers and restaurants form meaningful segments?
2.  What are customers saying about their experience?
3.  What factors influence delivery time or tip amount?
4.  When and where is demand likely to increase?

The final goal is to convert ML outputs into actionable, data-backed
business decisions.

------------------------------------------------------------------------

# Dataset

The project uses synthetic food-delivery data generated through prompt
engineering.

The planned tables are:

-   `customers.csv`
-   `restaurants.csv`
-   `orders.csv`
-   `deliveries.csv`
-   `drivers.csv`
-   `reviews.csv`
-   `payments.csv`

Important fields include customer demographics, restaurant category and
rating, order amount, delivery distance and time, preparation time, tip
amount, order timestamp, weather, traffic, reviews, and order status.

> **Important:** The data is synthetic, so the results are for learning
> and demonstration rather than production deployment.

------------------------------------------------------------------------

# Technologies

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   NLTK / VADER
-   Statsmodels
-   Prophet
-   Matplotlib
-   Seaborn
-   Jupyter Notebook
-   Git / GitHub
-   SQL

------------------------------------------------------------------------

# Day 1 --- Project Setup, Git & Synthetic Data Generation

## Objective

Set up the environment, establish Git workflow, design the dataset
schema, and generate realistic synthetic food-delivery data.

## Concepts

-   Git repository initialization
-   Git configuration
-   Branching
-   Commit practices
-   Prompt Engineering
-   P.T.C.F. framework
-   Few-shot prompting
-   Role-based prompting
-   Structured-output prompting
-   Synthetic data generation
-   Data schema design

## Dataset Design

The project represents:

``` text
Customers
Restaurants
Orders
Deliveries
Drivers
Reviews
Payments
```

## Deliverables

-   Git repository
-   Project folder structure
-   Data-generation script
-   Synthetic CSV datasets
-   Data dictionary
-   Initial Git commit

------------------------------------------------------------------------

# Day 2 --- Customer & Restaurant Segmentation

## Objective

Use unsupervised learning to identify hidden patterns among customers
and restaurants.

## Concepts

-   Unsupervised learning
-   Feature engineering
-   Feature selection
-   Missing-value treatment
-   Encoding
-   Standardization
-   K-Means
-   DBSCAN
-   Elbow Method
-   Silhouette Score
-   PCA
-   Cluster profiling
-   Business interpretation

## Customer Features

Examples include:

-   Total orders
-   Average order value
-   Total spending
-   Ordering frequency
-   Average rating given
-   Weekend orders
-   Late-night orders

## Restaurant Features

Examples include:

-   Total orders
-   Revenue
-   Average rating
-   Average preparation time
-   Cancellation rate
-   Average delivery time

Identifiers such as `customer_id` and `restaurant_id` are removed before
clustering.

## K-Means

K-Means groups similar observations around cluster centroids.

The number of clusters is evaluated using:

-   Elbow Method
-   Silhouette Score

## DBSCAN

DBSCAN is used to identify:

-   dense groups,
-   outliers,
-   noise.

Unlike K-Means, DBSCAN does not require the number of clusters
beforehand.

## PCA

PCA reduces dimensions for cluster visualization.

## Business Interpretation

Technical cluster labels such as `Cluster 0` and `Cluster 1` are
profiled using their original business features and then assigned
meaningful names such as:

-   Premium Frequent Diners
-   Occasional Budget Customers
-   Late-Night High-Value Customers

------------------------------------------------------------------------

# Day 3 --- Customer Feedback Analysis Using NLP

## Objective

Use Natural Language Processing to understand customer sentiment and
identify major causes of dissatisfaction.

## Concepts

-   NLP
-   Text preprocessing
-   Lowercasing
-   Tokenization
-   Stop-word removal
-   Lemmatization
-   Punctuation removal
-   TF-IDF
-   Sentiment analysis
-   Classification
-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion Matrix
-   VADER

## NLP Pipeline

``` text
Raw Review
    ↓
Lowercase
    ↓
Tokenization
    ↓
Stop-word Removal
    ↓
Lemmatization
    ↓
Punctuation Removal
    ↓
TF-IDF
    ↓
Classification
    ↓
Sentiment
```

## Models

Traditional ML approaches:

-   Naive Bayes
-   Support Vector Machine

Practical notebook results:

  Model           Accuracy   Precision   Recall   F1-score
  ------------- ---------- ----------- -------- ----------
  Naive Bayes       0.9515      0.9754   0.9515     0.9587
  SVM               0.9530      0.9542   0.9530     0.9536

SVM had slightly higher accuracy, while Naive Bayes had a slightly
higher F1-score in this experiment.

## VADER

VADER is a lexicon- and rule-based sentiment analyzer useful for:

-   slang,
-   emojis,
-   punctuation,
-   short reviews.

## Business Output

Negative reviews are analyzed for complaint themes such as:

-   Food Quality
-   Delivery
-   Service
-   Order issues

------------------------------------------------------------------------

# Day 4 --- Delivery Time & Tip Prediction

## Objective

Build supervised regression models to predict a continuous business
outcome.

Primary project target:

``` text
delivery_time_minutes
```

The same workflow can be adapted to `tip_amount`.

## Concepts

-   Supervised learning
-   Regression
-   Feature engineering
-   Train/test split
-   Random Forest
-   Decision trees
-   Ensemble learning
-   Ridge Regression
-   Lasso Regression
-   Cross-validation
-   Overfitting
-   MAE
-   RMSE
-   R²
-   Feature importance

## Features

Potential predictors include:

-   Delivery distance
-   Order amount
-   Number of items
-   Preparation time
-   Traffic
-   Weather
-   Time of day
-   Day of week
-   Restaurant rating
-   Restaurant category
-   Customer segment

## Model Comparison

  Model                    MAE     RMSE       R²
  ------------------- -------- -------- --------
  Linear Regression     3.9950   5.0039   0.9065
  Ridge Regression      3.9950   5.0039   0.9065
  Lasso Regression      4.0303   5.0533   0.9047
  Random Forest         4.1544   5.2096   0.8987

Linear Regression was selected because it gave the best test performance
while remaining simple and interpretable.

5-fold cross-validation produced a mean R² of approximately `0.9061`.

## Feature Importance

The strongest delivery-time signal was:

``` text
delivery_distance_km
```

Linear Regression coefficient:

``` text
+13.86
```

Random Forest importance:

``` text
delivery_distance_km ≈ 73.4%
```

Other important signals included high traffic and heavy rain.

------------------------------------------------------------------------

# Day 5 --- Hourly Demand Forecasting

## Objective

Forecast future Uber Eats order demand using time-series modeling.

## Concepts

-   Time-series data
-   Trend
-   Seasonality
-   Noise
-   Time-series decomposition
-   Stationarity
-   ADF test
-   Differencing
-   ARIMA
-   Prophet
-   Chronological train/test split
-   MAE
-   RMSE
-   MAPE

## Time-Series Preparation

Orders are aggregated into hourly order volume.

The analyzed hourly series contains approximately `4,321` observations
and was continuous without gaps.

## Decomposition

``` text
Observed
   =
Trend
+
Seasonality
+
Residual / Noise
```

## Stationarity

ADF test result:

``` text
ADF Statistic = -45.8499
p-value ≈ 0
```

The null hypothesis of a unit root was rejected, so the series was
treated as stationary for the ARIMA experiment.

## ARIMA

A search over candidate `(p,d,q)` configurations selected:

``` text
ARIMA(2,0,0)
```

Chronological split:

``` text
Training = 3,456 hours
Testing  = 865 hours
```

Performance:

``` text
MAE  = 2.6470
RMSE = 3.3119
MAPE = 28.43%
```

## Prophet

Prophet used the same chronological test period.

Daily and weekly seasonality were enabled; yearly seasonality was
disabled because the available history was insufficient.

Performance:

``` text
MAE  = 2.6539
RMSE = 3.3238
MAPE = 28.75%
```

## Final Forecast

ARIMA slightly outperformed Prophet on all three metrics, although the
difference was small.

ARIMA was selected as the final model.

A 7-day forecast produced:

``` text
168 hourly predictions
```

The forecast converged toward approximately `11.57 orders/hour`.

------------------------------------------------------------------------

# Day 6 --- End-to-End ML Pipeline & Business Insights

## Objective

Bring the individual ML components together and translate technical
results into business decisions.

## End-to-End Flow

``` text
Raw Data
   ↓
Cleaning
   ↓
Feature Engineering
   ↓
Modeling
   ↓
Evaluation
   ↓
Prediction
   ↓
Business Insight
   ↓
Business Recommendation
```

## Integrated Modules

1.  Customer / Restaurant Segmentation
2.  Sentiment Analysis
3.  Delivery Time / Tip Prediction
4.  Demand Forecasting

## Business Questions

-   Which customer segments are most valuable?
-   Which restaurant segments require intervention?
-   What are the biggest causes of negative customer experiences?
-   Which factors drive delivery delays?
-   What factors influence tip amounts?
-   When should additional delivery capacity be deployed?
-   Which locations and time periods are likely to experience demand
    spikes?

## Example Insights

### Customers

The analysis identified a High-Value Frequent Customers segment
containing approximately:

``` text
2,212 customers
44% of customers
```

Average lifetime spend was approximately `$6,245`, compared with
approximately `$3,663` for the Low-Engagement segment.

### Customer Complaints

Major complaint themes included:

``` text
Service          → 2,396 mentions
Delivery Delay   → 1,633 mentions
Food Quality     → 1,155 mentions
Incorrect Order  →   557 mentions
```

### Delivery

Delivery distance was the strongest predictor of delivery time.

### Demand

City-level hourly demand analysis identified location-specific peaks.
For example, Delhi showed a peak at hour 16 with 557 orders in the
analyzed city-hour aggregation.

These insights can support:

-   Driver allocation
-   Restaurant staffing
-   Capacity planning
-   Peak-period operations

------------------------------------------------------------------------

# Day 7 --- Finalization, Git Workflow & Presentation

## Objective

Finalize the project and demonstrate the complete ML solution from
business problem to model outcome.

## Presentation Structure

The final presentation should cover:

1.  Business Problem
2.  Dataset
3.  Data Preparation
4.  Segmentation
5.  NLP
6.  Regression
7.  Forecasting
8.  Business Impact
9.  Limitations
10. Future Scope

## Segmentation Presentation

Include:

-   K-Means
-   DBSCAN
-   PCA
-   Cluster interpretation

## NLP Presentation

Include:

-   Text preprocessing
-   TF-IDF
-   Sentiment model
-   Evaluation
-   Complaint themes

## Regression Presentation

Include:

-   Features
-   Models
-   Evaluation
-   Best model
-   Feature importance

## Forecasting Presentation

Include:

-   Decomposition
-   Stationarity
-   ARIMA
-   Prophet
-   Forecast comparison

## Git Finalization

Example commands:

``` bash
git status
git add .
git commit -m "Finalize business insights"
git switch main
git pull origin main
git merge feature/uber-eats-pipeline
```

Suggested meaningful commits:

``` text
Initialize Uber Eats analytics project
Generate synthetic order data
Implement customer segmentation
Add NLP sentiment analysis
Implement delivery time prediction
Add demand forecasting
Finalize business insights
```

------------------------------------------------------------------------

# Final Deliverables

By the end of Day 7:

-   Git repository
-   Synthetic datasets
-   Data dictionary
-   Data-cleaning pipeline
-   EDA notebook
-   K-Means implementation
-   DBSCAN implementation
-   PCA analysis
-   NLP preprocessing pipeline
-   TF-IDF implementation
-   Sentiment classification model
-   Regression models
-   Regression model comparison
-   ARIMA model
-   Prophet model
-   Forecast comparison
-   Business insights
-   Business recommendations
-   Final presentation
-   README documentation

------------------------------------------------------------------------

# Key Business Insights

1.  High-value frequent customers are an important retention
    opportunity.
2.  Service, delivery delays, food quality, and incorrect orders are
    major complaint themes.
3.  Delivery distance is the strongest delivery-time signal in the
    synthetic dataset.
4.  Traffic and weather provide additional delivery-time signals.
5.  City-level and hourly demand analysis can support targeted rider and
    restaurant staffing.
6.  Forecasting can support driver allocation and capacity planning
    around expected demand peaks.

------------------------------------------------------------------------

# Limitations

## Synthetic Data

The data was generated synthetically through prompt engineering and
should not be interpreted as real Uber Eats operational data.

## Sentiment Data

The review data contains repeated text patterns and imbalanced sentiment
classes. Approximately 84.8% of reviews were positive in the analyzed
dataset.

## Restaurant Clustering

Restaurant clustering showed weak natural separation, with silhouette
around `0.15`. These segments are therefore better treated as
operational groupings rather than perfectly separated populations.

## Demand Forecasting

MAPE was approximately 28%. Because hourly order counts are relatively
small, percentage errors can become large even when absolute errors are
low.

## Regression

The synthetic regression data contains limited predictive diversity
beyond major signals such as distance, traffic, and weather.

## DBSCAN

DBSCAN was more difficult to tune into useful segments than K-Means in
the experiments.

------------------------------------------------------------------------

# Future Scope

Possible improvements include:

-   Validate the models using real transactional and review data.
-   Add driver-level performance.
-   Use real GPS-based distance and routing information.
-   Include promotions and restaurant menu information.
-   Experiment with transformer/BERT-based NLP.
-   Add aspect-based sentiment analysis.
-   Extend forecasting to city and restaurant level.
-   Add weather and holiday variables as external forecasting features.
-   Build a live dashboard combining segmentation, sentiment, delivery
    prediction, and demand forecasting.

------------------------------------------------------------------------

# Project Structure

``` text
ml_capstone_project/
│
├── data/
│   ├── customers.csv
│   ├── restaurants.csv
│   ├── orders.csv
│   ├── deliveries.csv
│   ├── drivers.csv
│   ├── reviews.csv
│   └── payments.csv
│
├── notebooks/
│   ├── day2_segmentation.ipynb
│   ├── day3_nlp.ipynb
│   ├── day4_regression.ipynb
│   ├── day5_forecasting.ipynb
│   ├── day6_end_to_end.ipynb
│   
│
├── outputs/
│   ├── customer_segments.csv
│   ├── restaurant_segments.csv
│   ├── sentiment_results.csv
│   ├── delivery_predictions.csv
│   ├── demand_forecast.csv
│   └── model_comparison.csv
│
├── scripts/
├── presentation/
├── README.md
└── requirements.txt
```

------------------------------------------------------------------------

# Final Learning Outcome

This project demonstrates the progression from raw data to business
decision:

``` text
DATA
 ↓
EDA
 ↓
FEATURE ENGINEERING
 ↓
UNSUPERVISED ML
 ↓
NLP
 ↓
SUPERVISED ML
 ↓
TIME SERIES
 ↓
MODEL EVALUATION
 ↓
MODEL INTERPRETATION
 ↓
BUSINESS INSIGHTS
 ↓
BUSINESS RECOMMENDATIONS
```

The central lesson is that a strong ML project is not simply about using
a complex model.

A practical ML solution should:

1.  Start with a clear business problem.
2.  Prepare and understand the data.
3.  Create meaningful features.
4.  Select an appropriate algorithm.
5.  Validate the model correctly.
6.  Compare alternative approaches.
7.  Interpret the results.
8.  Understand limitations.
9.  Convert model outputs into business actions.
10. Communicate the complete solution clearly.
