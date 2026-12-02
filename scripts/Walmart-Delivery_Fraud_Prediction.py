# %% [markdown]
# ## 0. Imports
# 
# 

# %%
from IPython import get_ipython
from IPython.display import display, Markdown, HTML
import pandas as pd
import numpy as np  
import seaborn as sns
from matplotlib import pyplot as plt
import scipy.stats as ss
import plotly.graph_objects as go
import builtins
import scipy                 
scipy.interp = np.interp
from scikitplot import metrics as mt
from boruta import BorutaPy
from sklearn.model_selection import train_test_split,cross_val_score, cross_validate,StratifiedKFold,cross_val_predict, RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, recall_score, f1_score, precision_score, confusion_matrix, roc_auc_score, make_scorer
from sklearn.svm import SVC
from sklearn import svm
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

# %% [markdown]
# # 1. Business Understanding

# %% [markdown]
# ## 1.1. Motivation/Problem:
# 
# The Walmart Operations team identified missing items in delivery orders as a potential operational and financial risk.
# 
# The initial Exploratory Data Analysis (EDA) and Fraud Risk Score Framework revealed patterns associated with missing items, including operational segments with higher incident frequency and categories with greater financial exposure.
# 
# Based on these findings, the Operations team expressed interest in investigating whether a Machine Learning model could help identify potentially fraudulent orders and support more proactive investigation and prevention.
# 
# ## 1.2. Problem Analysis:
# 
# The Fraud Risk Score Framework provides a transparent and interpretable approach to identifying relatively high-risk segments based on operational and financial indicators.
# 
# However, the framework relies on predefined metrics, normalization procedures, and manually assigned weights. This approach provides a structured way to prioritize risk but may not fully capture complex relationships or interactions between variables.
# 
# Machine Learning was therefore investigated as a complementary approach to assess whether the available data could identify additional predictive patterns associated with missing-item incidents and potential fraud-related risk.
# 
# Unlike a manually defined scoring framework, Machine Learning algorithms can learn relationships and interactions between features from the training data.
# 
# However, their predictive effectiveness depends on the quality, relevance, and availability of the data, as well as the reliability of the target variable used during training.
# 
# Fraud Risk Score Framework vs. Machine Learning
# 
# - Statistical / rule-based approach	-- Data-driven predictive approach
# - Evaluates risk indicators individually	-- Can learn relationships and interactions between features
# - Combines indicators using a structured scoring methodology	-- Learns patterns from multiple features simultaneously
# - Transparent and interpretable	-- Can identify more complex patterns
# - Supports risk prioritisation	-- Evaluates potential predictive capability
# 
# ## 1.3. Project Objective:
# 
# The objective of this project was to investigate delivery-related missing items, identify operational and financial risk patterns, and evaluate whether the available data could support risk assessment and predictive modelling.
# 
# The project combined Exploratory Data Analysis, a statistical Fraud Risk Score Framework, and Machine Learning experiments to investigate potential fraud-related patterns and assess the predictive capabilities and limitations of the available data.
# 
# The ultimate goal was to determine the most practical approach for prioritizing risk using the available dataset and identify the data requirements for future fraud prediction initiatives.
# 
# ## 1.4. Solution:
# 
# The project combined an interpretable Fraud Risk Score Framework with Machine Learning experiments to assess delivery-related risk and investigate the predictive potential of the available data.
# 
# The Fraud Risk Score Framework provides a structured approach to risk prioritization, while Machine Learning was used to evaluate whether the available features can support predictive modelling of potential fraud-related patterns.
# 
# In the absence of confirmed fraud labels, a synthetic target variable was created to enable supervised Machine Learning experimentation.
# 
# The project also evaluates the limitations of this approach and identifies the requirements for developing more reliable fraud prediction models in the future.
# 
# ### 1.4.1. Synthetic Target Considerations:
# 
# In the absence of confirmed fraud labels, a synthetic target variable was created using predefined criteria based on missing-item rate and revenue-loss rate.
# 
# This approach enabled supervised Machine Learning experimentation using a proxy label associated with potentially suspicious operational and financial patterns.
# 
# However, the synthetic target does not represent confirmed fraudulent activity. Models trained on this target can learn the predefined criteria used to generate the labels rather than independently identify actual fraud.
# 
# Consequently, the Machine Learning results must be interpreted as an evaluation of the predictive capability of the available data against the synthetic target, rather than as evidence of actual fraud detection performance.
# 
# ## 1.5. Tools:
# 
# Python: Data processing, Exploratory Data Analysis, statistical analysis, feature engineering, Machine Learning modelling, and data visualization.
# 

# %% [markdown]
# # 2. Data Understanding
# 
# The datasets contain order-level and related information about customers, drivers, products, deliveries, and missing items.
# 
# The data was previously explored during the Exploratory Data Analysis phase to understand its structure, identify patterns, assess data quality, and investigate operational and financial factors associated with missing items.
# 
# The available attributes provide information that can be used for risk analysis and Machine Learning experimentation. However, the dataset does not contain confirmed fraud labels, and some variables may have limitations regarding their availability at the time a prediction would need to be made.
# 
# These limitations were considered during target creation, feature selection, and model evaluation.
# 

# %% [markdown]
# # 3. Solution Strategy
# 
# The solution strategy followed a structured analytical and Machine Learning approach, building upon the insights generated during the Exploratory Data Analysis and Fraud Risk Score Framework development.
# 
# Step 1 — Synthetic Target Creation
# 
# A synthetic target variable was created based on predefined thresholds associated with missing-item rate and revenue-loss rate to enable supervised Machine Learning experimentation.
# 
# Step 2 — Feature Engineering and Enrichment
# 
# The order-level dataset was prepared by creating relevant features identified during EDA and integrating risk-related attributes from the Fraud Risk Score Framework.
# 
# Step 3 — Machine Learning Model Development
# 
# Machine Learning algorithms were trained and evaluated using the prepared dataset.
# 
# Two modelling approaches were investigated:
# 
# ML Model A — Target Reproduction: The ability of the models was evaluated to reproduce the synthetic target using the available features.
# 
# ML Model B — Predictive Assessment: Direct and leakage-prone features were removed to evaluate the predictive capability of the remaining feature set.
# 
# Step 4 — Model Evaluation and Critical Assessment
# 
# Compare model performance using relevant evaluation metrics, investigate feature importance and potential target leakage, and assess the predictive limitations of the available data.
# 
# Step 5 — Final Recommendation
# 
# Evaluate the business applicability of the Fraud Risk Score Framework and Machine Learning approaches, determine the most practical solution for the current dataset, and identify the requirements for future fraud prediction development.

# %% [markdown]
# ## Helper Functions.

# %%
def jupyter_settings():
    
    # ---------------------------------------------------
    # MAGIC COMMANDS
    # ---------------------------------------------------
    
    ipython = get_ipython()
    
    if ipython:
        ipython.run_line_magic('matplotlib', 'inline')
    
    # ---------------------------------------------------
    # MATPLOTLIB SETTINGS
    # ---------------------------------------------------
    plt.style.use('bmh')
    plt.rcParams['figure.figsize'] = [25, 12]
    plt.rcParams['font.size'] = 18 
    
    # ---------------------------------------------------
    # NOTEBOOK WIDTH
    # ---------------------------------------------------
    display(HTML("<style>.container { width:100% !important; }</style>"))
    
    # ---------------------------------------------------
    # PANDAS SETTINGS
    # ---------------------------------------------------
    pd.options.display.max_columns = None
    pd.options.display.max_rows = 100 
    pd.set_option('display.expand_frame_repr', False)
    
    # ---------------------------------------------------
    # SEABORN
    # ---------------------------------------------------
    sns.set_theme(style="whitegrid")

    sns.set_theme(style="whitegrid", palette="muted")

jupyter_settings()

# ========================
# Data Description
# ========================

def data_dimensions(df, dataset_name=None):
    if dataset_name:
        print(f'\n=== Data Dimensions Summary: {dataset_name} ===')
    numb_rows = df.shape[0]
    numb_cols = df.shape[1]
    print(f'Number of Rows: {numb_rows}')
    print(f'Number of Columns: {numb_cols}')

    return numb_rows, numb_cols

#--/--

# ========================
# Descriptive Statistics
# ========================

def variables_summary(df, dataset_name=None):
    
    print('='*70)
    if dataset_name:
        print(f'Dataset - {dataset_name}')
    print('='*70)
    
    # =============================
    # Numerical Variables
    # =============================
    
    num = df.select_dtypes(include=['int64', 'float64'])
    
    if not num.empty:
        
        # IQR for outliers
        Q1 = num.quantile(0.25)
        Q3 = num.quantile(0.75)
        IQR = Q3 - Q1
        
        outliers = ((num < (Q1 - 1.5 * IQR)) | 
                    (num > (Q3 + 1.5 * IQR))).sum()
        
        num_summary = num.agg(['min','max','mean','median','std','skew','kurt']).T
        num_summary['range'] = num_summary['max'] - num_summary['min']
        num_summary['outliers_count'] = outliers
        num_summary = num_summary.reset_index().rename(columns={'index':'attribute'})

        # Reorder columns
        num_summary = num_summary[
            ['attribute', 'min', 'max', 'range',
            'mean', 'median', 'std', 'skew', 'kurt',
            'outliers_count']]
        
        print('\n Numerical Summary:\n')
        display(num_summary)
    
    # =============================
    # Categorical Variables
    # =============================
    
    cat = df.select_dtypes(exclude=['int64','float64','datetime64[ns]'])
    
    if not cat.empty:
        
        cat_summary = pd.DataFrame({
            'attribute': cat.columns,
            'unique_values': cat.nunique().values,
            'most_frequent': cat.mode().iloc[0].values,
            'frequency': [
                cat[col].value_counts().iloc[0]
                for col in cat.columns
            ]
        })
        
        print('\n Categorical Summary:\n')
        display(cat_summary)
    
    return

# --/--

def variables_summary_plots(df):
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

    for col in numeric_cols:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram
        sns.histplot(df[col], kde=True, ax=axes[0])
        axes[0].set_title(f'Histogram - {col}')

        # Boxplot
        sns.boxplot(x=df[col], ax=axes[1])
        axes[1].set_title(f'Boxplot - {col}')

        plt.tight_layout()
        plt.show()

    return

#--/--

def bar_value(plot, decimals=3, vertical=True, offset=0.01):
    
    for p in plot.patches:
        # Height or width of the bar
        if vertical:
            val = p.get_height()
            x = p.get_x() + p.get_width() / 2
            y = val + abs(val) * offset if pd.notnull(val) else 0
        else:
            val = p.get_width()
            x = val + abs(val) * offset if pd.notnull(val) else 0
            y = p.get_y() + p.get_height() / 2
        
        # Only if the value is not NaN
        if pd.notnull(val):
            plot.text(
                x=x,
                y=y,
                s=f'{val:.{decimals}f}',
                ha='center' if vertical else 'left',
                va='bottom' if vertical else 'center'
            )


# %% [markdown]
# # 4. Data Description

# %% [markdown]
# ## 4.1. Loading data

# %%
# Reading data on Windows
data_path = 'C:/Users/Igor/Repos/Walmart-Delivery-Fraud-Detection/notebooks_ML/datasets/'


df_final_risk_summary_raw = pd.read_csv (data_path + 'df_final_risk_summary.csv', low_memory=False)
df_merge_ord_miss_prod_raw = pd.read_csv (data_path + 'df_merge_ord_miss_prod.csv', low_memory=False)   
df_customers_raw = pd.read_csv (data_path + 'df_customers_4.csv', low_memory=False)
df_drivers_raw = pd.read_csv (data_path + 'df_drivers_4.csv', low_memory=False)

# Merging datasets for unified analysis
df_ml_raw = pd.merge(df_merge_ord_miss_prod_raw, df_customers_raw, on='customer_id', how='left')

df_ml = pd.merge(df_ml_raw, df_drivers_raw, on='driver_id', how='left')

# reading data on Mac
# from pathlib import Path

# data_path_1 = Path('/Users/igorazevedo/Desktop/Walmart-Delivery-Fraud-Detection-main/datasets')

# df_orders_raw = pd.read_csv (data_path_1 / 'orders.csv', low_memory=False)
# df_missing_items_raw = pd.read_csv (data_path_1 / 'missing_items_data.csv', low_memory=False)
# df_products_raw = pd.read_csv (data_path_1 / 'products_data.csv', low_memory=False)
# df_customers_raw = pd.read_csv (data_path_1 / 'customers_data.csv', low_memory=False)
# df_drivers_raw = pd.read_csv (data_path_1 / 'drivers_data.csv', low_memory=False)

# %%
df_final_risk_summary_raw.sample()

# %%
df_ml.sample()

# %% [markdown]
# ## 4.2. Variables Filter
# 

# %%
df_final_risk_summary_1 = df_final_risk_summary_raw.copy()
df_ml_1 = df_ml.copy()

# %% [markdown]
# ### 4.2.1. Columns Filter

# %% [markdown]
# #### 4.2.1.1. Unnecessry Columns
# 
# The following attributes are not used in any stage of this Machine Learning project because
# they are identifiers, redundant variables, or attributes that do not provide additional
# predictive information.
# 
# - IDs;
# - Product names;
# - Product categories (since macro_category already represents the product group);
# - Driver name;
# - Customer name;
# - Missing flag (since it is redundant with items_missing);
# - Delivery_hour (since the hour feature is extracted from it);
# - Date (since month and day_of_week are already extracted from it).

# %%
df_ml_1.columns

# %%
cols_to_drop = ['date','delivery_hour', 'driver_id', 'customer_id','missing_flag','missing_product_id_1','missing_product_id_2', 'missing_product_id_3', 
                'product_name_1', 'product_category_1','product_name_2', 'product_category_2', 'product_name_3', 'product_category_3',
                'customer_name','driver_name']

df_ml_1 = df_ml_1.drop(columns=cols_to_drop)

# %%
df_ml_1.columns

# %% [markdown]
# #### 4.2.1.2. Filtering Columns Macro Category 1,2,3 and Product Price 1,2,3

# %% [markdown]
# ##### 4.2.1.2.1. Orders with 3 missing items

# %%
df_ml_filt = df_ml_1[df_ml['items_missing'] == 3]

# %%
df_ml_filt[['macro_category_1', 'product_price_1',
       'macro_category_2','product_price_2',
       'macro_category_3', 'product_price_3']]

# %% [markdown]
# Macro category and product price of orders with 2 and 3 missing items are the same as the product 1, therefore, it is possible to remove them with out damage the dataset and the prediction.

# %% [markdown]
# ##### 4.2.1.2.2. Orders with 2 missing items

# %%
df_ml_filt_2 = df_ml_1[df_ml_1['items_missing'] == 2]

# %%
df_ml_filt_2[['macro_category_1', 'product_price_1',
       'macro_category_2','product_price_2',
       'macro_category_3', 'product_price_3']][(df_ml_filt_2['macro_category_1'] == 'Supermarket') & 
                                               (df_ml_filt_2['macro_category_2'] == 'Supermarket')]

# %% [markdown]
# 116 orders have macro category as supermaket for the first and second product, therefore, it is possible to delete the macro category 2. 
# 
# For the prices, they are similar, threfore, it is posible to delete the product price 2 and consider only the product price 1.

# %%
df_ml_filt_2[['macro_category_1', 'product_price_1',
       'macro_category_2','product_price_2',
       'macro_category_3', 'product_price_3']][(df_ml_filt_2['macro_category_1'] == 'Electronics') & 
                                               (df_ml_filt_2['macro_category_2'] == 'Supermarket')]

# %% [markdown]
# For the orders above, the electronics are the most important for thr train and test, therefore, the macro category 2 and product price 2 can be deleted.

# %%
cols_to_drop = ['macro_category_2','product_price_2', 'macro_category_3', 'product_price_3']

df_ml_1 = df_ml_1.drop(columns=cols_to_drop)

# %%
df_ml_1.columns

# %% [markdown]
# ## 4.3. Check NA

# %% [markdown]
# ### 4.3.1. df_ml dataset

# %%
df_ml_1.isna().sum().reset_index()

# %%
df_ml_1['macro_category_1'].unique()

# %%
# Necessary to change the nan values in macro_category_1 to 'No Missing Item' for the model to work, as it cannot handle nan values in categorical variables.
df_ml_1['macro_category_1'] = df_ml_1['macro_category_1'].fillna('No Missing Item') 

# %%
df_ml_1['macro_category_1'].value_counts()

# %% [markdown]
# ### 4.3.2. df_final_risk_summary_1 dataset

# %%
df_final_risk_summary_1.isna().sum().reset_index()

# %% [markdown]
# No nan values on this dataset.

# %% [markdown]
# ## 4.4. Columns Rename 

# %%
print(df_ml_1.columns, '\n')
print(df_final_risk_summary_1.columns, '\n')


# %% [markdown]
# Columns that need to be renamed:
# 
# Dataset df_ml_1 - 'macro__category_1', 'product_price_1'.

# %%
df_ml_1 = df_ml_1.rename(columns={'macro_category_1': 'macro_category', 'product_price_1': 'product_price'})

# %%
print(df_ml_1.columns)


# %% [markdown]
# ## 4.5. Data Dimensions

# %%
print(data_dimensions(df_ml_1, 'ML Dataset'), '\n')
print(data_dimensions(df_final_risk_summary_1, 'Final Risk Summary Dataset'), '\n')

# %% [markdown]
# ## 4.6. Data Types

# %% [markdown]
# ### 4.6.1. df_ml_1 dataset

# %%
df_ml_1.dtypes

# %% [markdown]
# ### 4.6.2. df_final_risk_summary_1 dataset

# %%
df_final_risk_summary_1.dtypes

# %% [markdown]
# Not necessary to update the columns types.

# %% [markdown]
# # 5. Descriptive Statistics

# %%
df_ml_2 = df_ml_1.copy()
df_final_risk_summary_2 = df_final_risk_summary_1.copy()

# %% [markdown]
# ## 5.1. df_ml_2 dataset

# %%
variables_summary(df_ml_2, dataset_name='Orders')
variables_summary_plots(df_ml_2)

# %% [markdown]
# ### 5.1.1. Numerical Attributes – Distributional Behavior & Machine Learning Implications
# 
# The numerical variables present distributional characteristics that have direct implications for machine learning modeling, particularly regarding feature scaling, model sensitivity, and predictive signal strength.
# 
# Monetary-related variables, such as order_amount, product_price, and revenue_loss, exhibit extreme positive skewness and high kurtosis, indicating the presence of heavy-tailed distributions with significant outliers. Product price and revenue loss, in particular, show exceptionally high skewness (>7) and kurtosis (>50), suggesting that a small subset of transactions carries disproportionately large financial impact.
# 
# From a modeling perspective, this implies that:
# 
# * These variables may dominate model behavior, especially in tree-based models
# * They are likely to contribute significantly to fraud detection, as fraud tends to be associated with high-value anomalies
# 
# In contrast, operational variables such as items_delivered, hour, customer_age, and driver_trips exhibit near-symmetric distributions with low skewness and negative kurtosis, indicating stable and well-distributed patterns across observations.
# 
# These features are:
# 
# * Structurally consistent
# * Less influenced by extreme values
# * Useful for capturing baseline operational behavior rather than anomaly signals
# 
# The most critical variable for modeling remains items_missing, which displays strong right skewness and high kurtosis, combined with a clear zero-inflated distribution. The majority of observations contain zero missing items, while a small subset presents one or more missing units.
# 
# From an Machine Learning perspective:
# 
# * This variable acts as a primary anomaly indicator
# * Its sparsity introduces class imbalance at the feature level
# * It is highly informative when combined with financial variables (e.g., revenue_loss)
# 
# Overall, the numerical structure suggests that fraud detection should focus on rare, high-impact deviations, reinforcing the need for models capable of capturing non-linear patterns and interactions between sparse anomalies and financial magnitude.

# %% [markdown]
# ### 5.1.2. Categorical Attributes Behaviour
# 
# The categorical variables exhibit varying levels of cardinality and predictive relevance, with important implications for encoding strategies and model performance.
# 
# Low- to medium-cardinality variables such as:
# 
# * region
# * month
# * day_of_week
# * period
# * customer_age_group
# * driver_age_group
# * trip_bin
# 
# are well-suited for modeling and can be effectively transformed using standard encoding techniques (e.g., one-hot encoding). These variables provide contextual and behavioral information that may contribute to fraud detection when combined with other features.
# 
# The variable macro_category is highly imbalanced, with a dominant category representing the majority of observations. While this may limit its standalone predictive power, it remains relevant due to its strong relationship with financial variables and potential interaction effects.
# 
# In contrast, driver_id_type shows extremely low variability (almost all observations belong to a single category), which reduces its usefulness for modeling and may lead to negligible contribution in predictive performance.
# 
# High-cardinality identifiers such as order_id should be excluded from modeling, as they do not provide generalizable patterns and may introduce noise.
# 
# Overall, categorical variables are not strong predictors in isolation, but they play a crucial role in enabling machine learning models to capture interaction effects, particularly when combined with financial and operational anomaly features.

# %% [markdown]
# ### 5.1.3. Overall
# 
# The dataset structure indicates that fraud detection relies on a combination of:
# 
# * Sparse anomaly signals (items_missing)
# * Heavy-tailed financial variables (revenue_loss, product_price)
# * Contextual categorical attributes (period, category, customer/driver profiles)
# 
# This reinforces that fraud is not driven by single variables, but by interactions between features, highlighting the importance of machine learning models capable of capturing non-linear relationships and complex patterns across heterogeneous data types.

# %% [markdown]
# # 6. Data Featuring

# %%
df_ml_3 = df_ml_2.copy()
df_final_risk_summary_3 = df_final_risk_summary_2.copy()

# %% [markdown]
# ## 6.1. Feature Engineering

# %% [markdown]
# ### 6.1.1. Creating Features for the Machine Learning Model

# %%
# Step 1 — Creating features on order level - main metrics for the ML model

df_ml_3['missing_rate'] = df_ml_3['items_missing'] / (df_ml_3['items_delivered'] + df_ml_3['items_missing'])

df_ml_3['revenue_loss_rate'] = df_ml_3['revenue_loss'] / df_ml_3['order_amount']


# Step 2 - Treating missing values in the new features - filling with 0, as it makes sense to consider that if there are no missing items, the missing rate
#  is 0, and if there is no revenue loss, the revenue loss rate is also 0.

df_ml_3['revenue_loss_rate'] = df_ml_3['revenue_loss_rate'].fillna(0)
df_ml_3['missing_rate'] = df_ml_3['missing_rate'].fillna(0)

# Step 3 - Flag simple (incidence) feature - to indicate whether there were any missing items in the order, which can be a strong signal of potential fraud.

df_ml_3['missing_flag'] = (df_ml_3['items_missing'] > 0).astype(int)

# Step 4 - Price Binning - to create categorical features based on price ranges, which can capture non-linear relationships with the target variable.

# Bin Product Price
bins = [0,10,25,50,100,300,1000]

labels = [
'Very Low ($0-10)',
'Low ($10-25)',
'Medium ($25-50)',
'High ($50-100)',
'Very High ($100-300)',
'Premium ($300+)'
]

df_ml_3['price_bin'] = pd.cut(
    df_ml_3['product_price'],
    bins=bins,
    labels=labels
).astype(object)

# Necessary to change the nan values in price_bin to 0 for the model to work, as it cannot handle nan values in categorical variables.
df_ml_3['price_bin'] = df_ml_3['price_bin'].fillna(0)

# # This method is effective for improving Logistic Regression models

# %%
df_ml_3.sample(1)

# %% [markdown]
# #### 6.1.2. Creating Target (Fraud Proxy Metric) - Synthetic Fraud Target (Fraud Flag)

# %% [markdown]
# Fraud was defined as orders exhibiting both high operational anomaly (missing_rate) and high financial impact (revenue_loss_rate), using the 90th percentile of each metric as thresholds.
# 
# The resulting synthetic fraud target represented approximately 6.5% of the dataset, creating a highly imbalanced classification scenario. The target was defined independently of the Risk Score, which was retained as a potential input feature for evaluating its predictive contribution.

# %%
missing_thr = df_ml_3['missing_rate'].quantile(0.90)
rev_loss_thr = df_ml_3['revenue_loss_rate'].quantile(0.90)

df_ml_3['fraud_flag'] = (
    (df_ml_3['missing_rate'] > missing_thr) &
    (df_ml_3['revenue_loss_rate'] > rev_loss_thr)
).astype(int)

# %%
df_ml_3.head(10).T

# %% [markdown]
# #### 6.1.2.1. Target Validation

# %%
df_ml_3['fraud_flag'].mean()


# %%
df_ml_3['fraud_flag'].value_counts(normalize=True)

# %% [markdown]
# ### 6.1.3. Conecting Fraud Risk Score and Risk Level to Machine Learning Model
# 
# The segment-level Fraud Risk Score and Risk Level were mapped to individual orders in the Machine Learning dataset, enriching order-level data with aggregated risk indicators.
# 
# The Risk Score represents a weighted statistical assessment of operational, customer, and driver-related risk factors. Although it was not designed to directly classify fraudulent orders, it may provide useful predictive information when combined with other features.
# 
# The synthetic fraud target, in contrast, was defined using extreme missing_rate and revenue_loss_rate values. Therefore, the Risk Score and fraud flag capture different aspects of risk and are not expected to perfectly align.
# 
# Although fraudulent orders presented a higher average Risk Score, the limited separation between classes indicates that the score alone is insufficient to accurately distinguish positive and negative cases. This supports its evaluation as a potential Machine Learning feature rather than a standalone fraud predictor.

# %%
# It is necessary to bring these two attributes to order level, in order to have them merged to ML dataset and used to calculate the risk score 
# for each order.

df_risk = df_final_risk_summary_3.copy()

# ---------------------------------------------------
# FUNCTION: GET RISK INFO
# ---------------------------------------------------

def get_risk_info(attribute, segment, df_risk):

    segment = str(segment)

    row = df_risk[
        (df_risk['attribute'] == attribute) &
        (df_risk['segment'] == segment)
    ]

    if len(row) > 0:
        return row[['risk_score_0_100', 'risk_level']].values[0]

    return [None, None]

# ---------------------------------------------------
# FUNCTION: CALCULATE ORDER RISK
# ---------------------------------------------------

def calculate_order_risk(row, df_risk, debug=False):

    attributes = {
        "period": row['period'],
        "month": row['month'],
        "day_of_week": row['day_of_week'],
        "region": row['region'],
        "customer_age_group": row['customer_age_group'],
        "driver_id_type": row['driver_id_type'],
        "driver_age_group": row['driver_age_group'],
        "trip_bin": row['trip_bin'],
        "price_bin": row['price_bin'],
        "macro_category": row['macro_category']
    }

    scores = []

    for attr, seg in attributes.items():
        score, _ = get_risk_info(attr, seg, df_risk)

        if score is not None:
            scores.append(score)

    if debug:
        print(f"Matched scores: {len(scores)}")

    if len(scores) > 0:
        return sum(scores) / len(scores)

    return None

# ---------------------------------------------------
# APPLY
# ---------------------------------------------------

df_ml_3['risk_score_0_100'] = df_ml_3.apply(lambda row: calculate_order_risk(row, df_risk, debug=False), axis=1)

# %%
# ---------------------------------------------------
# CREATING RISK LEVELS
# ---------------------------------------------------

q1 = df_ml_3['risk_score_0_100'].quantile(0.25)
q2 = df_ml_3['risk_score_0_100'].quantile(0.50)
q3 = df_ml_3['risk_score_0_100'].quantile(0.75)

def risk_level(score):

    if score <= q1:
        return "Low Risk"
    elif score <= q2:
        return "Moderate Risk"
    elif score <= q3:
        return "High Risk"
    else:
        return "Critical Risk"

df_ml_3['risk_level'] = df_ml_3['risk_score_0_100'].apply(risk_level)

# %%
df_ml_3.sample(1)


# %% [markdown]
# #### 6.1.3.1.  Risk Score Feature vs Target Relationship Analysis

# %%
df_ml_3['risk_score_0_100'].describe()

# %%
df_ml_3.groupby('fraud_flag')['risk_score_0_100'].describe()

# %%
df_ml_3['risk_score_0_100'].isna().mean()

# %%
calculate_order_risk(df_ml_3.iloc[0], df_risk, debug=True)

# %% [markdown]
# # 7. Exploratory Data Analysis (EDA)

# %%
df_ml_4 = df_ml_3.copy()

# %% [markdown]
# ## 7.1. Univariate Analysis

# %% [markdown]
# ### 7.1.1. Target Variable

# %%
fraud_counts = df_ml_4['fraud_flag'].value_counts().sort_index()

ax = fraud_counts.plot(kind='bar')

ax.set_xlabel('Number of Fraudulent Orders')
ax.set_ylabel('Number of Orders')
ax.set_title('Distribution of Fraudulent Orders')

# Add values on top of bars
ax.bar_label(ax.containers[0])

plt.show()

# %% [markdown]
# ### 7.1.2. Numerical Variables

# %%
a = df_ml_4.select_dtypes(include=['int64', 'float64'])

a.hist(bins = 25);

# %% [markdown]
# The dataset reveals that fraudulent behavior is not driven by average patterns, but by rare, high-impact events characterized by extreme values in missing items and revenue loss. Most variables show high concentration near normal behavior, reinforcing the need for machine learning models capable of detecting subtle and non-linear anomalies rather than relying on simple thresholds.
# 
# While the risk score provides a stable and continuous measure of structural risk, its limited separation between fraud and non-fraud cases highlights the importance of combining multiple behavioral features through machine learning to improve detection performance.

# %% [markdown]
# ### 7.1.3. Categorical Variables

# %%
cat_attributes = df_ml_4.select_dtypes(
    exclude=['int64', 'float64', 'datetime64[ns]']
).copy()

cols_drop = ['order_id', 'customer_age_group', 'driver_age_group', 'trip_bin', 'price_bin' ]
cat_attributes = cat_attributes.drop(columns=cols_drop, errors='ignore')

# %%
plt.subplot(2,4,1)
a = df_ml_4[df_ml_4['macro_category'] != 0]
sns.countplot(x=a['macro_category'])

plt.subplot(2,4,2)
sns.countplot(x=a['period'])

plt.subplot(2,4,3)
sns.countplot(x=a['region'])

plt.subplot(2,4,4)
sns.countplot(x=a['month'])

plt.subplot(2,4,5)
sns.countplot(x=a['day_of_week'])

plt.subplot(2,4,6)
sns.countplot(x=a['driver_id_type'])

plt.subplot(2,4,7)
sns.countplot(x=a['risk_level'])



# %%
def countplot_with_labels(ax, data, column):

    order = data[column].value_counts().index

    palette = 'viridis'

    if column == 'risk_level':
        palette = {
            'Low Risk': 'green',
            'Moderate Risk': 'yellow',
            'High Risk': 'orange',
            'Critical Risk': 'red'
        }

    sns.countplot(
        x=data[column],
        hue=data[column],
        order=order,
        palette=palette,
        legend=False,
        ax=ax
    )

    ax.tick_params(axis='x', rotation=45)
    ax.set_title(column, fontsize=10)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f'{int(height)}',
                (p.get_x() + p.get_width() / 2., height),
                ha='center',
                va='bottom',
                fontsize=8
            )

# filter
a = df_ml_4[df_ml_4['macro_category'] != 0]

# columns
cols = [
    'macro_category',
    'period',
    'region',
    'month',
    'day_of_week',
    'driver_id_type',
    'risk_level'
]

# create subplots
fig, axes = plt.subplots(2, 4, figsize=(18,10))
axes = axes.flatten()

# Calling the function (this is usually missing)
for i, col in enumerate(cols):
    countplot_with_labels(axes[i], a, col)

# removing the last empty subplot
fig.delaxes(axes[-1])

plt.tight_layout()
plt.show()  

# %% [markdown]
# ## 7.2. Bivariate Analysis

# %% [markdown]
# ### 7.2.1. Fraud Flag by Region

# %%
ba_1 = df_ml_4[['order_id','region', 'fraud_flag']].groupby(['region', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'region', y = 'order_id', hue = 'fraud_flag', data = ba_1);
bar_value(plot)

# %% [markdown]
# ### 7.2.2. Fraud Flag by Month

# %%
ba_2 = df_ml_4[['order_id','month', 'fraud_flag']].groupby(['month', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'month', y = 'order_id', hue = 'fraud_flag', data = ba_2);
bar_value(plot)

# %% [markdown]
# ### 7.2.3. Fraud Flag by Day of Week

# %%
ba_3 = df_ml_4[['order_id','day_of_week', 'fraud_flag']].groupby(['day_of_week', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'day_of_week', y = 'order_id', hue = 'fraud_flag', data = ba_3);
bar_value(plot)

# %% [markdown]
# ### 7.2.4. Fraud Flag by Period

# %%
ba_4 = df_ml_4[['order_id','period', 'fraud_flag']].groupby(['period', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'period', y = 'order_id', hue = 'fraud_flag', data = ba_4);
bar_value(plot)

# %% [markdown]
# ### 7.2.5. Fraud Flag by Macro Category

# %%
ba_5 = df_ml_4[df_ml_4['macro_category'] != 'No Missing Item']

ba_5 = ba_5[['order_id','macro_category', 'fraud_flag']].groupby(['macro_category', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'macro_category', y = 'order_id', hue = 'fraud_flag', data = ba_5);
bar_value(plot)

# %% [markdown]
# ### 7.2.6. Fraud Flag by Customer Age Group

# %%
ba_6 = df_ml_4[['order_id','customer_age_group', 'fraud_flag']].groupby(['customer_age_group', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'customer_age_group', y = 'order_id', hue = 'fraud_flag', data = ba_6);
bar_value(plot)

# %% [markdown]
# ### 7.2.7. Fraud Flag by Driver Age Group

# %%
ba_7 = df_ml_4[['order_id','driver_age_group', 'fraud_flag']].groupby(['driver_age_group', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'driver_age_group', y = 'order_id', hue = 'fraud_flag', data = ba_7);
bar_value(plot)

# %% [markdown]
# ### 7.2.8. Fraud Flag by Driver ID Type

# %%
ba_8 = df_ml_4[['order_id','driver_id_type', 'fraud_flag']].groupby(['driver_id_type', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'driver_id_type', y = 'order_id', hue = 'fraud_flag', data = ba_8);
bar_value(plot)

# %% [markdown]
# ### 7.2.9. Fraud Flag by Trip Bin

# %%
ba_9 = df_ml_4[['order_id','trip_bin', 'fraud_flag']].groupby(['trip_bin', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'trip_bin', y = 'order_id', hue = 'fraud_flag', data = ba_9);
bar_value(plot)

# %% [markdown]
# ### 7.2.10. Fraud Flag by Price Bin

# %%
ba_10 = df_ml_4[df_ml_4['price_bin'] != 0]

ba_10 = ba_10[['order_id','price_bin', 'fraud_flag']].groupby(['price_bin', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'price_bin', y = 'order_id', hue = 'fraud_flag', data = ba_10);
bar_value(plot)

# %% [markdown]
# ### 7.2.11. Fraud Flag by Risk Level

# %%
ba_11 = df_ml_4[['order_id','risk_level', 'fraud_flag']].groupby(['risk_level', 'fraud_flag']).count().reset_index()

plot = sns.barplot(x = 'risk_level', y = 'order_id', hue = 'fraud_flag', data = ba_11);
bar_value(plot)

# %% [markdown]
# ## 7.3. Multivariate Analysis

# %% [markdown]
# ### 7.3.1. Numerical Attributes

# %%
num_attributes = df_ml_4.select_dtypes(include=['int64', 'float64'])# select all columns by the type, in this case, numeric

correlation = num_attributes.corr(method='pearson')
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)

# the closer the color blue the higher the negative correlation - higher the attribute A lower the attribute B, and vice versa
# the closer the color red the higher the positive correlation - higher the attribute A higher the attribute B, and vice versa

# pearson method only used on numerical variables

# %% [markdown]
# The rule-based framework provides a structured and interpretable way to assess fraud risk, while the machine learning model extends this approach by learning patterns directly from data. However, when trained on variables used to define the target, the model should be interpreted as a generalization of the framework rather than a fully independent fraud detection system.
# 
# The strong correlation between missing-related and revenue-related variables with the synthetic fraud target is expected, as the target was constructed based on these features. This introduces a degree of bias and partial data leakage, meaning the model primarily learns to replicate the rule-based definition rather than independently detecting fraud. However, this does not invalidate the model; instead, it positions it as a validation and generalization of the fraud risk framework, with additional capability to capture non-linear interactions between variables.
# 
# “Fraud is primarily driven by operational anomalies, particularly missing items behavior, rather than customer or driver characteristics. Financial impact amplifies the signal but does not independently define fraud. Additionally, strong multicollinearity among operational features suggests the need for careful feature selection to avoid redundancy in modeling.”
# 
# 
# 

# %% [markdown]
# ### 7.3.2. Categorical Attributes

# %%
# ---------------------------------------------------
# 1. Cramer's'S V  Function (ROBUST)
# ---------------------------------------------------
def cramers_v(x, y):
    cm = pd.crosstab(x, y)

    # aavoid empt tables
    if cm.size == 0:
        return np.nan

    n = cm.values.sum()

    # avoid invalid division
    if n <= 1:
        return np.nan

    chi2 = ss.chi2_contingency(cm)[0]

    r, k = cm.shape

    phi2 = chi2 / n
    phi2corr = builtins.max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))

    kcorr = k - ((k - 1) ** 2) / (n - 1)
    rcorr = r - ((r - 1) ** 2) / (n - 1)

    denom = builtins.min((kcorr - 1), (rcorr - 1))

    if denom <= 0:
        return np.nan

    return np.sqrt(phi2corr / denom)

# ---------------------------------------------------
# 2. Select Categorical Attributes
# ---------------------------------------------------
cat_attributes = df_ml_4.select_dtypes(
    exclude=['int64', 'float64', 'datetime64[ns]']
).copy()

# Remove irrelevant columns
cols_drop = ['order_id']
cat_attributes = cat_attributes.drop(columns=cols_drop, errors='ignore')

# ---------------------------------------------------
# 3. Add Target
# ---------------------------------------------------
df_cat = cat_attributes.copy()
df_cat['fraud_flag'] = df_ml_4['fraud_flag']

# Transform all columns to string (ensures consistency)
for col in df_cat.columns:
    df_cat[col] = df_cat[col].astype(str)

# ---------------------------------------------------
# 4. Remove Columns with Low Variability
# ---------------------------------------------------
df_cat = df_cat.loc[:, df_cat.nunique() > 1]

# ---------------------------------------------------
# 5. Create Cramer's V Matrix
# ---------------------------------------------------
cols = df_cat.columns

cramers_matrix = pd.DataFrame(
    np.zeros((len(cols), len(cols))),
    index=cols,
    columns=cols
)

for col1 in cols:
    for col2 in cols:
        cramers_matrix.loc[col1, col2] = cramers_v(df_cat[col1], df_cat[col2])

# ---------------------------------------------------
# 6. HEATMAP
# ---------------------------------------------------
plt.figure(figsize=(14, 12))

sns.heatmap(
    cramers_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Cramér's V Correlation Heatmap (Categorical Features + Target)")
plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

# %% [markdown]
# Cramér’s V requires sufficient variability across categorical variables. Columns with low cardinality or single unique values were removed to ensure statistical validity.
# 
# Fraud in this dataset is primarily driven by product-related factors and abnormal missing item behavior, rather than by operational context or customer/driver characteristics. The strongest associations are observed with price and product category, indicating that fraud is concentrated in high-impact transactions rather than being randomly distributed.
# 
# Additionally, fraud events are rare but financially significant, reinforcing the idea that the problem is characterized by low frequency and high severity. Missing item patterns emerge as the core signal, while revenue loss acts as an amplifier, highlighting economically relevant cases instead of independently defining fraud.
# 
# Despite its relevance for segmentation, the Fraud Risk Framework shows limited alignment with the synthetic fraud target at the order level, suggesting that it captures structural risk patterns but not actual fraudulent events. This reinforces the need for machine learning approaches, as fraud is better explained by interactions between variables and non-linear relationships rather than isolated factors.

# %% [markdown]
# ## 7.4. Derivated Variables Filter (Pos EDA)

# %%
# The following attributes were used during the Exploratory Data Analysis (EDA) and to integrate
# the Fraud Risk Score and Risk Level into the Machine Learning dataset.

# However, they are excluded from model training because they are derived features that duplicate
# information already contained in their original variables.

# - Period (derived from hour);
# - Customer age group (derived from customer_age);
# - Driver age group (derived from driver_age);
# - Trip bin (derived from driver_trips).
# - Price bin (derived from product_price);
# - Risk Level (derived from risk_score_0_100);


cols_to_drop = ['order_id','period','customer_age_group', 'driver_age_group', 'trip_bin', 'price_bin', 'risk_level']

df_ml_4 = df_ml_4.drop(columns=cols_to_drop)

# %% [markdown]
# # 8. Data Preparation for the machine learning model

# %%
df_ml_5 = df_ml_4.copy()
df_ml_5.head(1)

# %% [markdown]
# ## 8.1. Normalization

# %%
# The attribute risk_score_0_100 presents an approximately normal distribution without significant outliers.
# Therefore, StandardScaler (Z-score Standardization) is applied.

# Standardization (Z-score)
from sklearn.preprocessing import StandardScaler

std_scaler = StandardScaler()
df_ml_5['risk_score_0_100'] = std_scaler.fit_transform(df_ml_5[['risk_score_0_100']])

# %%
b = df_ml_5.select_dtypes(include=['int64', 'float64'])

b['risk_score_0_100'].hist(bins = 25);

# %% [markdown]
# ## 8.2. Rescaling

# %%
# Numerical Attributes that do not need scaling:

# items_missing - Discrete numerical variable (0, 1, 2, 3)
# missing_flag - categorical binary variable (0/1)
# fraud_flag - Target variable (0/1)
# hour - Cyclical variable (will be transformed into sin/cos features)
# month - Cyclical variable (will be transformed into sin/cos features)
# risk_score_0_100 - already scaled using StandardScaler (Z-score normalization) due to its normal distribution.

# Numerical Attributes that need scaling:

# RobustScaler Scaling - Use for numerical variables with significant outliers (high skewness) and non-normal distribution, 
# as robust scaling is more effective for features with strong outliers.

# order_amount
# product_price
# revenue_loss
# missing_rate	
# revenue_loss_rate

from sklearn.preprocessing import RobustScaler

robust_scaler = RobustScaler()

cols_robust = [
    'order_amount',
    'product_price',
    'revenue_loss',
    'missing_rate',
    'revenue_loss_rate'
]

df_ml_5[cols_robust] = robust_scaler.fit_transform(df_ml_5[cols_robust])

# StandardScaler Scaling (Z-score) - Use for numerical variables without significant outliers (low skewness) and non-normal distribution.

# items_delivered	
# customer_age	
# driver_age	
# driver_trips	

# from sklearn.preprocessing import StandardScaler

# std_scaler = StandardScaler()

cols_standard = [
    'items_delivered',
    'customer_age',
    'driver_age',
    'driver_trips'
]

df_ml_5[cols_standard] = std_scaler.fit_transform(df_ml_5[cols_standard])

# %% [markdown]
# ## 8.3. Tranformation

# %% [markdown]
# ### 8.3.1. Encoding

# %%
d = df_ml_5.select_dtypes(exclude=['int64', 'float64'])
d.head(5)

# %%
# Categgorical variables:

# region
# No natural order between regions → One-Hot Encoding
df_ml_5 = pd.get_dummies(df_ml_5, columns=['region'], prefix='region',dtype=int)

# macro_category
# No natural order between categories → One-Hot Encoding
df_ml_5 = pd.get_dummies(df_ml_5, columns=['macro_category'], prefix='macro_category',dtype=int)

# driver_id_type
# No natural order between categories → One-Hot Encoding
df_ml_5 = pd.get_dummies(df_ml_5, columns=['driver_id_type'], prefix='driver_id_type',dtype=int)

# day_of_week
# as it is a variable that presents order or scale, ordinal encoding is used
day_of_week_dict = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6}
df_ml_5['day_of_week'] = df_ml_5['day_of_week'].map(day_of_week_dict)

# %% [markdown]
# ### 8.3.2. Nature Tranformation (Cyclical Variables)

# %%
# includes all numerical variables with cyclical nature

# hour
df_ml_5['hour_sin'] = df_ml_5['hour'].apply(lambda x: np.sin(x * (2. * np.pi/24))) # 24 because it is the number of hours of the day
df_ml_5['hour_cos'] = df_ml_5['hour'].apply(lambda x: np.cos(x * (2. * np.pi/24)))

# day_of_week
df_ml_5['day_of_week_sin'] = df_ml_5['day_of_week'].apply(lambda x: np.sin(x * (2. * np.pi/7))) # 7 because it is the number of days of the week
df_ml_5['day_of_week_cos'] = df_ml_5['day_of_week'].apply(lambda x: np.cos(x * (2. * np.pi/7)))

# month
df_ml_5['month_sin'] = df_ml_5['month'].apply(lambda x: np.sin(x * (2. * np.pi/12))) # 12 because it is the number of months
df_ml_5['month_cos'] = df_ml_5['month'].apply(lambda x: np.cos(x * (2. * np.pi/12)))

# %%
df_ml_5.head(5)

# %% [markdown]
# # Dividing the Machine Learning Project into 2 Models: ML Model A and ML Model B

# %% [markdown]
# From now now the Machine Learning project will be devided into two models: ML Model A (including all features) and ML Model B (excluding the risk score and risk level features). 
# 
# This is to evaluate the impact of these features on model performance and to ensure that the model is not overly reliant on them.

# %% [markdown]
# ML Model A: How accurately can the model reproduce the synthetic fraud target using features that are directly related to its definition?
# 
# ML Model B: Can the model identify potential fraud patterns based on independent characteristics of orders, customers, drivers, products, regions, and delivery context, without relying on variables that directly reveal whether missing items occurred?

# %% [markdown]
# # A. ML Model A (Includinf All Feaures)

# %% [markdown]
# # A.9. Data Split and Feature Selection

# %%
df_ml_6_A = df_ml_5.copy()

# %% [markdown]
# ## A.9.1. Split Dataframe Into Prediction Variables & Target variable

# %%
# first, delete original cyclical nature variables that originated derived cyclical nature variables. They are deleted because they contain 
# the same information as the derivatives.

cols_drop = ['hour', 'month', 'day_of_week']
df_ml_6_A = df_ml_6_A.drop(cols_drop, axis =1)

# %%
df_ml_6_A.columns

# %%
#1. split Prediction Variables & Target Variable
X = df_ml_6_A.drop(columns = 'fraud_flag', axis = 1)
y = df_ml_6_A['fraud_flag']

# Standardize column names
X.columns = X.columns.str.replace(' ', '_', regex=False)

# Check dimensions
print(X.shape)
print(y.shape)

# %% [markdown]
# ## A.9.2. Splitting Dataset into Train and Test

# %%
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.30,random_state=42,stratify=y)

# Number of rows on the trainin set.
print("Training Set:")
print(X_train.shape)

# The quantity of each value (0 and 1) of the variable 'fraud_flag' on the training set.
print(np.bincount(y_train))

# Number of rows on the testing set.
print("\nTesting Set:")
print(X_test.shape)

# The quantity of each value (0 and 1) of the variable 'fraud_flag' on the testing set.
print(np.bincount(y_test))

# %% [markdown]
# ## A.9.3. Boruta as Feature Selector

# %%
# Applying Boruta only on Training Set to avoid data leakage.

# Official Boruta requires NumPy format

X_np = X_train.values
y_np = y_train.values

# Configure estimator for Boruta

model_tuned = RandomForestClassifier( n_estimators=100, 
                                     max_depth=5, 
                                     class_weight='balanced_subsample',  # Essential for fraud detection
                                     random_state=42, 
                                     n_jobs=-1)

# Initialize Boruta selector

feat_selector = BorutaPy(estimator=model_tuned, n_estimators='auto', verbose=2, random_state=42, max_iter=50)

# Fit Boruta using ONLY the training set

feat_selector.fit(X_np, y_np)

# Selected features

final_columns = X_train.columns[feat_selector.support_].tolist()

# Tentative features

tentative_columns = X_train.columns[feat_selector.support_weak_].tolist()

# Confirmed + Tentative

all_selected_columns = final_columns + tentative_columns

print(
    f"Selection concluded! Variables selected: "
    f"{len(all_selected_columns)} of {X_train.shape[1]}"
)



# %% [markdown]
# ## A.9.4. Features from Boruta

# %%
# Confirmed features
# Get the names of the selected features directly
# (feat_selector.support_ acts as a mask over X.columns)

cols_selected_boruta = X_train.columns[feat_selector.support_].tolist()

# Rejected features
# Get the names of the features that were not selected

cols_not_selected_boruta = X_train.columns[~feat_selector.support_].tolist()

# Feature ranking
# Create a ranking DataFrame showing 1 (most relevant), 2, 3, etc.

feature_ranks = feat_selector.ranking_

ranking_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Ranking': feature_ranks,
    'Status': [
        'Confirmed' if sel else
        'Tentative' if weak else
        'Rejected'
        for sel, weak in zip(
            feat_selector.support_,
            feat_selector.support_weak_
        )
    ]
})

# Sort the ranking so the best features (Rank 1) appear at the top
ranking_df = ranking_df.sort_values(by='Ranking')

display(ranking_df)

# %% [markdown]
# ## A.9.5. Feature Selection

# %%
# Preserve all original features for Cross-Validation and future models

X_train_all = X_train.copy()
X_test_all = X_test.copy()

# Final selected features from Boruta and manual selection

cols_selected_boruta = final_columns.copy()

# Apply selected features from Boruta to Training and Testing sets

X_train = X_train_all[cols_selected_boruta].copy()
X_test = X_test_all[cols_selected_boruta].copy()

# Check dimensions

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("\nSelected features:")
print(X_train.columns.tolist())

print("\nTraining target distribution:")
print(np.bincount(y_train))

print("\nTesting target distribution:")
print(np.bincount(y_test))

# %% [markdown]
# # A.10. MACHIE LEARMING MODELING

# %% [markdown]
# ## A.10.1. Random Forest Classifier Model

# %%
# Random Forest Classifier

rf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', n_jobs=-1, random_state=42)

# Train model

rf.fit(X_train, y_train)

# Prediction

yhat_rf = rf.predict(X_test)
yproba_rf = rf.predict_proba(X_test)[:, 1]

# Performance

result_rf = pd.DataFrame([{
    "Model": "Random Forest Classifier",
    "Accuracy": accuracy_score(y_test, yhat_rf),
    "Kappa Score": cohen_kappa_score(y_test, yhat_rf),
    "Recall": recall_score(y_test, yhat_rf),
    "F1-Score": f1_score(y_test, yhat_rf),
    "Precision Score": precision_score(y_test, yhat_rf),
    "ROC AUC Score": roc_auc_score(y_test, yproba_rf)
}])

# Classification Report

print(classification_report(y_test, yhat_rf))

display(result_rf)

# Feature Importance

importance_rf = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Top 10 features

display(importance_rf.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_rf, normalize=False, figsize=(8, 8))


# %% [markdown]
# ### A.10.1.1. Random Forest — Cross-Validation

# %% [markdown]
# Insight — Feature Selection and Model Evaluation: Cross-Validation vs. Holdout Testing
# 
# The two approaches serve different purposes and evaluate different aspects of the modeling process.
# 
# The Random Forest holdout model uses the 13 features selected by Boruta from the full training set. This approach evaluates how well the model performs on an independent test set using a fixed set of selected features.
# 
# In contrast, the Cross-Validation approach starts with all 30 original features and runs Boruta within each fold before training the Random Forest. This allows feature selection to be performed independently in each training fold, reducing the risk of information leakage between the training and validation subsets.
# 
# Therefore, the two approaches provide complementary insights:
# 
# Holdout Testing (13 features): Evaluates the predictive performance of a Random Forest using the features selected by Boruta on the full training set.
# 
# Cross-Validation (30 features): Evaluates the consistency and predictive performance of the complete feature selection and modeling process across different data subsets.
# 
# An important distinction is that Cross-Validation does not necessarily select the same 13 features in every fold. The selected features may vary, allowing us to assess how stable the feature selection process is.
# 
# Overall, the holdout model evaluates a fixed feature set, while Cross-Validation evaluates the broader feature selection and modeling pipeline. Their results should therefore be interpreted as complementary evaluations rather than as a direct comparison of identical modeling configurations.

# %%
# Cross-Validation configuration

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

scoring = {
    'accuracy': 'accuracy',
    'kappa': make_scorer(cohen_kappa_score),
    'recall': 'recall',
    'f1': 'f1',
    'precision': 'precision',
    'roc_auc': 'roc_auc'
}

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy(estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# Random Forest estimator inside Cross-Validation

rf_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42, n_jobs=1)

# Pipeline: Boruta + Random Forest

rf_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('classifier', rf_estimator_cv)
])

# Run Random Forest - Cross-Validation

rf_cv = cross_validate(rf_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=-1, return_estimator=True)


# %% [markdown]
# ### A.10.1.2. Random Forest — Cross-Validation Performance

# %%
# Random Forest - CV Performance

cv_result_rf = pd.DataFrame({'Model Name': 
    ['Random Forest Classifier'],
    'Average Accuracy CV': [f"{np.mean(rf_cv['test_accuracy']):.4f} +/- {np.std(rf_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(rf_cv['test_kappa']):.4f} +/- {np.std(rf_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(rf_cv['test_recall']):.4f} +/- {np.std(rf_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(rf_cv['test_f1']):.4f} +/- {np.std(rf_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(rf_cv['test_precision']):.4f} +/- {np.std(rf_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(rf_cv['test_roc_auc']):.4f} +/- {np.std(rf_cv['test_roc_auc']):.4f}"]
})

display(cv_result_rf)


# %% [markdown]
# ### A.10.1.3.  Feature Importance — Random Forest — Cross-Validation

# %%
# 8.2 Feature Importance — Cross-Validation
# Feature Importance across the 10 folds

fold_importances = []

for estimator in rf_cv['estimator']:

    boruta_fold = estimator.named_steps['boruta']
    rf_fold = estimator.named_steps['classifier']

    selected_mask = boruta_fold.support_

    fold_importance = pd.Series(
        0.0,
        index=X_train_all.columns
    )

    fold_importance.loc[
        X_train_all.columns[selected_mask]
    ] = rf_fold.feature_importances_

    fold_importances.append(fold_importance)

# Combine feature importance from all folds

importance_rf_cv = pd.DataFrame(fold_importances)

cv_feature_importance_rf = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_rf_cv.mean().values,
    'Importance Std': importance_rf_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_rf.head(10).round(5))

# %% [markdown]
# ### A.10.1.4. Classification Report and Confusion Matrix — Random Forest — Cross-Validation

# %%
# Out-of-fold predictions

yhat_rf_cv = cross_val_predict(rf_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=-1)

# Classification Report

print(classification_report(y_train, yhat_rf_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_rf_cv, normalize=False, figsize=(8, 8))


# %% [markdown]
# ## A.10.2. Extra Trees Classifier Model

# %%
# Model
et = ExtraTreesClassifier(n_estimators=100, max_depth=6, class_weight='balanced', n_jobs=-1, random_state=42)

# Train model
et.fit(X_train, y_train)

# Prediction
yhat_et = et.predict(X_test)
yproba_et = et.predict_proba(X_test)[:, 1]

# Performance

result_et = pd.DataFrame([{
    "Model": "Extra Trees Classifier",
    "Accuracy": accuracy_score(y_test, yhat_et),
    "Kappa Score": cohen_kappa_score(y_test, yhat_et),
    "Recall": recall_score(y_test, yhat_et),
    "F1-Score": f1_score(y_test, yhat_et),
    "Precision Score": precision_score(y_test, yhat_et),
    "ROC AUC Score": roc_auc_score(y_test, yproba_et)
}])

# Classification report
print(classification_report(y_test, yhat_et))

display(result_et)

# Feature Importance

importance_et = pd.Series(et.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Top 10 features

display(importance_et.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_et, normalize=False, figsize=(8, 8))

# %% [markdown]
# ### A.10.2.1. Extra Trees — Cross-Validation

# %%
# Extra Trees - Cross-Validation

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy(estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# Extra Trees estimator inside Cross-Validation

et_estimator_cv = ExtraTreesClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42, n_jobs=1)

# Pipeline: Boruta + Extra Trees

et_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('classifier', et_estimator_cv)
])

# Run Extra Trees - Cross-Validation

et_cv = cross_validate( et_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=1, return_estimator=True)

# %% [markdown]
# ### A.10.2.2. Extra Trees — Cross-Validation Performance

# %%
# Extra Trees - CV Performance

cv_result_et = pd.DataFrame({
    'Model Name': ['Extra Trees Classifier'],
    'Average Accuracy CV': [f"{np.mean(et_cv['test_accuracy']):.4f} +/- {np.std(et_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(et_cv['test_kappa']):.4f} +/- {np.std(et_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(et_cv['test_recall']):.4f} +/- {np.std(et_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(et_cv['test_f1']):.4f} +/- {np.std(et_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(et_cv['test_precision']):.4f} +/- {np.std(et_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(et_cv['test_roc_auc']):.4f} +/- {np.std(et_cv['test_roc_auc']):.4f}"]
})

display(cv_result_et)

# %% [markdown]
# ### A.10.2.3. Feature Importance — Extra Trees — Cross-Validation

# %%
# Feature Importance across the 10 folds

fold_importances_et = []

for estimator in et_cv['estimator']:

    boruta_fold = estimator.named_steps['boruta']
    et_fold = estimator.named_steps['classifier']

    selected_mask = boruta_fold.support_

    fold_importance = pd.Series(
        0.0,
        index=X_train_all.columns
    )

    fold_importance.loc[
        X_train_all.columns[selected_mask]
    ] = et_fold.feature_importances_

    fold_importances_et.append(fold_importance)

# Combine feature importance from all folds

importance_et_cv = pd.DataFrame(fold_importances_et)

cv_feature_importance_et = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_et_cv.mean().values,
    'Importance Std': importance_et_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_et.head(10).round(5))

# %% [markdown]
# ### A.10.2.4. Classification Report and Confusion Matrix — Extra Trees — Cross-Validation

# %%
# Out-of-fold predictions

yhat_et_cv = cross_val_predict(et_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=1)

# Classification Report

print(classification_report(y_train, yhat_et_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_et_cv, normalize=False, figsize=(8, 8))

# %% [markdown]
# ## A.10.3.  LGBM Classifier Model

# %%
# Model

lgbm = LGBMClassifier(n_jobs=-1, class_weight='balanced', importance_type='gain', verbosity=-1,random_state=42)

# Train model

lgbm.fit(X_train, y_train)

# Prediction

yhat_lgbm = lgbm.predict(X_test)
yproba_lgbm = lgbm.predict_proba(X_test)[:, 1]

# Performance

result_lgbm = pd.DataFrame([{
    "Model": "LGBM Classifier",
    "Accuracy": accuracy_score(y_test, yhat_lgbm),
    "Kappa Score": cohen_kappa_score(y_test, yhat_lgbm),
    "Recall": recall_score(y_test, yhat_lgbm),
    "F1-Score": f1_score(y_test, yhat_lgbm),
    "Precision Score": precision_score(y_test, yhat_lgbm),
    "ROC AUC Score": roc_auc_score(y_test, yproba_lgbm)
}])

# Classification report

print(classification_report(y_test, yhat_lgbm))

display(result_lgbm)

# Feature Importance

importance_lgbm = pd.Series(lgbm.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Top 10 features

display(importance_lgbm.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_lgbm, normalize=False, figsize=(8, 8))

# %% [markdown]
# ### A.10.3.1. LGBM — Cross-Validation

# %%
# LightGBM - Cross-Validation

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy(estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# LightGBM estimator inside Cross-Validation

lgbm_estimator_cv = LGBMClassifier(class_weight='balanced', importance_type='gain', verbosity=-1, random_state=42, n_jobs=1)

# Pipeline: Boruta + LightGBM

lgbm_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('classifier', lgbm_estimator_cv)
])

# Run LightGBM - Cross-Validation

lgbm_cv = cross_validate(lgbm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=1, return_estimator=True)

# %% [markdown]
# ### A.10.3.2. LGBM — Cross-Validation Performance

# %%
# LightGBM - CV Performance

cv_result_lgbm = pd.DataFrame({
    'Model Name': ['LGBM Classifier'],
    'Average Accuracy CV': [f"{np.mean(lgbm_cv['test_accuracy']):.4f} +/- {np.std(lgbm_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(lgbm_cv['test_kappa']):.4f} +/- {np.std(lgbm_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(lgbm_cv['test_recall']):.4f} +/- {np.std(lgbm_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(lgbm_cv['test_f1']):.4f} +/- {np.std(lgbm_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(lgbm_cv['test_precision']):.4f} +/- {np.std(lgbm_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(lgbm_cv['test_roc_auc']):.4f} +/- {np.std(lgbm_cv['test_roc_auc']):.4f}"]
})

display(cv_result_lgbm)

# %% [markdown]
# ### A.10.3.3. Feature Importance — LGBM — Cross-Validation

# %%
# Feature Importance across the 10 folds

fold_importances_lgbm = []

for estimator in lgbm_cv['estimator']:

    boruta_fold = estimator.named_steps['boruta']
    lgbm_fold = estimator.named_steps['classifier']

    selected_mask = boruta_fold.support_

    fold_importance = pd.Series(
        0.0,
        index=X_train_all.columns
    )

    fold_importance.loc[
        X_train_all.columns[selected_mask]
    ] = lgbm_fold.feature_importances_

    fold_importances_lgbm.append(fold_importance)

# Combine feature importance from all folds

importance_lgbm_cv = pd.DataFrame(fold_importances_lgbm)

cv_feature_importance_lgbm = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_lgbm_cv.mean().values,
    'Importance Std': importance_lgbm_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_lgbm.head(10).round(5))

# %% [markdown]
# ### A.10.3.4. Classification Report and Confusion Matrix — LGBM — Cross-Validation

# %%
# Out-of-fold predictions

yhat_lgbm_cv = cross_val_predict(lgbm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=1)

# Classification Report

print(classification_report(y_train, yhat_lgbm_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_lgbm_cv, normalize=False, figsize=(8, 8))

# %% [markdown]
# ## A.10.4.  Support Vector Machine Classifier Model

# %%
# Model

svm = Pipeline([('scaler', StandardScaler()), ('classifier', SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42))])

# Train model

svm.fit(X_train, y_train)

# Prediction

yhat_svm = svm.predict(X_test)
yproba_svm = svm.predict_proba(X_test)[:, 1]

# Performance

result_svm = pd.DataFrame([{
    "Model": "Support Vector Machine",
    "Accuracy": accuracy_score(y_test, yhat_svm),
    "Kappa Score": cohen_kappa_score(y_test, yhat_svm),
    "Recall": recall_score(y_test, yhat_svm),
    "F1-Score": f1_score(y_test, yhat_svm),
    "Precision Score": precision_score(y_test, yhat_svm),
    "ROC AUC Score": roc_auc_score(y_test, yproba_svm)
}])

# Classification Report

print(classification_report(y_test, yhat_svm))

display(result_svm)

# Feature Importance using Permutation Importance

perm_svm = permutation_importance(svm, X_test, y_test, scoring='f1', n_repeats=10, random_state=42, n_jobs=-1)
importance_svm = pd.Series(perm_svm.importances_mean, index=X_test.columns).sort_values(ascending=False)

# Top 10 features

display(importance_svm.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_svm, normalize=False, figsize=(8, 8))

# %% [markdown]
# ### A.10.4.1. Support Vector Machine — Cross-Validation

# %%
# SVM - Cross-Validation

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy( estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# SVM estimator inside Cross-Validation

svm_estimator_cv = SVC( kernel='rbf', class_weight='balanced', probability=True, random_state=42)

# Pipeline: Boruta + StandardScaler + SVM

svm_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('scaler', StandardScaler()),
    ('classifier', svm_estimator_cv)
])

# Run SVM - Cross-Validation

svm_cv = cross_validate(svm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=1, return_estimator=True)

# %% [markdown]
# ### A.10.4.2. Support Vector machine — Cross-Validation Performance

# %%
# SVM - CV Performance

cv_result_svm = pd.DataFrame({
    'Model Name': ['Support Vector Machine'],
    'Average Accuracy CV': [f"{np.mean(svm_cv['test_accuracy']):.4f} +/- {np.std(svm_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(svm_cv['test_kappa']):.4f} +/- {np.std(svm_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(svm_cv['test_recall']):.4f} +/- {np.std(svm_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(svm_cv['test_f1']):.4f} +/- {np.std(svm_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(svm_cv['test_precision']):.4f} +/- {np.std(svm_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(svm_cv['test_roc_auc']):.4f} +/- {np.std(svm_cv['test_roc_auc']):.4f}"]
})

display(cv_result_svm)

# %% [markdown]
# ### A.10.4.3. Feature Importance — Support Vector Machine — Cross-Validation

# %%
# Feature Importance across the 10 folds

fold_importances_svm = []

X_train_array = X_train_all.to_numpy()

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_array, y_train)):

    # Validation data for this fold

    X_val_fold = X_train_array[val_idx]
    y_val_fold = y_train.iloc[val_idx]

    # Retrieve fitted Pipeline from Cross-Validation

    svm_fold = svm_cv['estimator'][fold]

    # Permutation Importance

    perm_svm_fold = permutation_importance(svm_fold, X_val_fold, y_val_fold, scoring='f1', n_repeats=10, random_state=42, n_jobs=1
)

    # Store feature importance

    fold_importance = pd.Series(
        perm_svm_fold.importances_mean,
        index=X_train_all.columns
    )

    fold_importances_svm.append(fold_importance)

# Combine feature importance from all folds

importance_svm_cv = pd.DataFrame(fold_importances_svm)

cv_feature_importance_svm = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_svm_cv.mean().values,
    'Importance Std': importance_svm_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_svm.head(10).round(5))

# %% [markdown]
# ### A.10.4.4. Classification Report and Confusion Matrix — Support Vector Machine — Cross-Validation

# %%
# Out-of-fold predictions

yhat_svm_cv = cross_val_predict(svm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=1)

# Classification Report

print(classification_report(y_train, yhat_svm_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_svm_cv, normalize=False, figsize=(8, 8))

# %% [markdown]
# ## A.10.5. Performance Comparison

# %% [markdown]
# ### A.10.5.1. Performance Comparison Models

# %%
performance = pd.concat([result_et, result_lgbm, result_rf, result_svm], ignore_index=True)

metrics = ['Accuracy', 'Kappa Score', 'Recall', 'F1-Score', 'Precision Score', 'ROC AUC Score']

for metric in metrics:
    display(Markdown(f"### Sorted by {metric}"))
    display(performance.sort_values(metric, ascending=False))

# %% [markdown]
# ### A.10.5.2. Performance Comparison Models - Cross Validation

# %%
performance = pd.concat([cv_result_et, cv_result_lgbm, cv_result_rf, cv_result_svm], ignore_index=True)

metrics = ['Average Accuracy CV', 'Average Kappa CV', 'Average Recall CV', 'Average F1 CV', 'Average Precision CV', 'Average ROC AUC CV']

for metric in metrics:
    display(Markdown(f"### Sorted by {metric}"))
    display(performance.sort_values(metric, ascending=False))

# %% [markdown]
# ## A.10.6. ML Model A – Performance Evaluation and Key Findings

# %% [markdown]
# Four classification models were evaluated using a holdout test set and 10-fold stratified cross-validation: Extra Trees, LightGBM, Random Forest, and Support Vector Machine.
# 
# 1. Model Performance
# 
# LightGBM and Random Forest achieved the strongest overall results. LightGBM achieved perfect performance across all metrics on the holdout test set, while Random Forest achieved nearly identical results, with 99.93% Accuracy, 98.98% Recall, 99.49% F1-score, 100% Precision, and a ROC AUC of 1.00.
# 
# During cross-validation, both LightGBM and Random Forest achieved perfect results across all evaluation metrics, with zero standard deviation.
# 
# SVM and Extra Trees also demonstrated very high Recall and ROC AUC scores. However, their lower Precision and F1-scores indicated a higher number of false-positive classifications, resulting in less balanced classification performance.
# 
# 2. Feature Importance and Consistency
# 
# For Random Forest, the three most influential features were:
# 
# missing_rate: 36.94%
# 
# revenue_loss_rate: 21.23%
# 
# revenue_loss: 17.46%
# 
# Together, these features accounted for approximately 75.6% of the total feature importance on the holdout test set.
# 
# The feature importance analysis showed a consistent pattern across the test set and cross-validation, with the same variables remaining highly influential and presenting similar importance values.
# 
# This consistency indicates that the model's predictions were primarily driven by variables directly associated with the synthetic target definition.
# 
# 3. Cross-Validation Methodological Validation
# 
# The near-perfect performance remained consistent after correcting the feature-selection procedure and incorporating Boruta within each cross-validation fold.
# 
# This indicates that the relationship between the selected features and the synthetic target is strong and consistently reproduced across different data splits.
# 
# 4. Limitations and Interpretation
# 
# The target variable, fraud flag, was synthetically constructed using criteria directly related to missing-item and revenue-loss behavior, particularly missing_rate and revenue_loss_rate.
# 
# ML Model A also includes these variables, along with other related features such as items_missing, revenue_loss, missing_flag, and risk_score_0_100, which was derived from the Fraud Risk Score Framework.
# 
# Consequently, the near-perfect performance primarily demonstrates the models' ability to reproduce and generalize the predefined target-generation criteria rather than independently identify confirmed fraudulent activity.
# 
# 5. Conclusion
# 
# ML Model A serves as a baseline for evaluating how effectively Machine Learning models can reproduce the synthetic fraud target using the available features, including variables directly associated with the target definition.
# 
# LightGBM and Random Forest were the strongest-performing models, while SVM and Extra Trees demonstrated high sensitivity to the positive class but generated more false-positive classifications.
# 
# The next experiment, ML Model B, will provide a complementary evaluation by removing target-related and framework-derived features to investigate whether Machine Learning can identify patterns associated with the synthetic fraud target using independent operational, customer, driver, and product characteristics.

# %% [markdown]
# # B. ML Model B (Excluding Feaures Directly Associated to the Targer Variable)

# %% [markdown]
# ML Model B – Independent Predictive Features
# 
# ML Model B aims to evaluate whether potential fraud patterns can be identified using independent characteristics of orders, customers, drivers, products, regions, and delivery context, rather than relying on features that directly indicate whether missing items occurred or quantify their associated financial losses.
# 
# To achieve this, features directly related to missing items, revenue loss, and the Fraud Risk Score Framework were removed, including items_missing, missing_rate, revenue_loss, revenue_loss_rate, missing_flag, and risk_score_0_100. Additionally, macro_category_No Missing Item was excluded because it directly represents information related to the absence of missing items.
# 
# The product price feature was excluded because it was derived from missing-item records and indirectly revealed whether an order contained missing items, creating target leakage.
# 
# Macro category was removed because it perfectly identified whether an order had missing items, directly revealing target-related information and introducing data leakage.
# 
# This approach reduces potential target leakage and allows the model to investigate whether underlying operational and contextual characteristics provide meaningful predictive signals for the synthetic fraud target.

# %% [markdown]
# # B.9. Data Split and Feature Selection

# %%
df_ml_6_B = df_ml_5.copy()

# %% [markdown]
# ## B.9.1. Split Dataframe Into Prediction Variables & Target variable

# %%
# Delete original cyclical nature variables that originated derived cyclical nature variables. They are deleted because they contain 
# the same information as the derivatives.

# Delete the features that are directly associated with the target variable and featurees that are directly related to missing items.

# The product price feature is excluded because it was derived from missing-item records and indirectly revealed whether an order 
# contained missing items, creating target leakage.

# Macro category is removed because it perfectly identified whether an order had missing items, directly revealing target-related 
# information and introducing data leakage.

cols_drop = ['hour', 'month', 'day_of_week', 'items_missing', 'missing_rate', 'revenue_loss', 'revenue_loss_rate', 'missing_flag', 
             'risk_score_0_100', 'macro_category_No Missing Item', 'macro_category_Supermarket', 'macro_category_Electronics', 'product_price']
df_ml_6_B = df_ml_6_B.drop(cols_drop, axis =1)

# %%
df_ml_6_B.columns

# %%
#1. split Prediction Variables & Target Variable
X = df_ml_6_B.drop(columns = 'fraud_flag', axis = 1)
y = df_ml_6_B['fraud_flag']

# Standardize column names
X.columns = X.columns.str.replace(' ', '_', regex=False)

# Check dimensions
print(X.shape)
print(y.shape)

# %% [markdown]
# ## B.9.2. Splitting Dataset into Train and Test

# %%
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.30,random_state=42,stratify=y)

# Number of rows on the trainin set.
print("Training Set:")
print(X_train.shape)

# The quantity of each value (0 and 1) of the variable 'fraud_flag' on the training set.
print(np.bincount(y_train))

# Number of rows on the testing set.
print("\nTesting Set:")
print(X_test.shape)

# The quantity of each value (0 and 1) of the variable 'fraud_flag' on the testing set.
print(np.bincount(y_test))

# %% [markdown]
# ## B.9.3. Boruta as Feature Selector

# %%
# Applying Boruta only on Training Set to avoid data leakage.

# Official Boruta requires NumPy format

X_np = X_train.values
y_np = y_train.values

# Configure estimator for Boruta

model_tuned = RandomForestClassifier( n_estimators=100, 
                                     max_depth=5, 
                                     class_weight='balanced_subsample',  # Essential for fraud detection
                                     random_state=42, 
                                     n_jobs=-1)

# Initialize Boruta selector

feat_selector = BorutaPy(estimator=model_tuned, n_estimators='auto', verbose=2, random_state=42, max_iter=50)

# Fit Boruta using ONLY the training set

feat_selector.fit(X_np, y_np)

# Selected features

final_columns = X_train.columns[feat_selector.support_].tolist()

# Tentative features

tentative_columns = X_train.columns[feat_selector.support_weak_].tolist()

# Confirmed + Tentative

all_selected_columns = final_columns + tentative_columns

print(
    f"Selection concluded! Variables selected: "
    f"{len(all_selected_columns)} of {X_train.shape[1]}"
)



# %% [markdown]
# ## B.9.4. Features from Boruta

# %%
# Confirmed features
# Get the names of the selected features directly
# (feat_selector.support_ acts as a mask over X.columns)

cols_selected_boruta = X_train.columns[feat_selector.support_].tolist()

# Rejected features
# Get the names of the features that were not selected

cols_not_selected_boruta = X_train.columns[~feat_selector.support_].tolist()

# Feature ranking
# Create a ranking DataFrame showing 1 (most relevant), 2, 3, etc.

feature_ranks = feat_selector.ranking_

ranking_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Ranking': feature_ranks,
    'Status': [
        'Confirmed' if sel else
        'Tentative' if weak else
        'Rejected'
        for sel, weak in zip(
            feat_selector.support_,
            feat_selector.support_weak_
        )
    ]
})

# Sort the ranking so the best features (Rank 1) appear at the top
ranking_df = ranking_df.sort_values(by='Ranking')

display(ranking_df)

# %% [markdown]
# ## B.9.5. Feature Selection

# %%
# Preserve all original features for Cross-Validation and future models

X_train_all = X_train.copy()
X_test_all = X_test.copy()

# Final selected features from Boruta and manual selection

cols_selected_boruta = final_columns.copy()

# Apply selected features from Boruta to Training and Testing sets

X_train = X_train_all[cols_selected_boruta].copy()
X_test = X_test_all[cols_selected_boruta].copy()

# Check dimensions

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("\nSelected features:")
print(X_train.columns.tolist())

print("\nTraining target distribution:")
print(np.bincount(y_train))

print("\nTesting target distribution:")
print(np.bincount(y_test))

# %% [markdown]
# # B.10. MACHIE LEARMING MODELING

# %% [markdown]
# ## B.10.1. Random Forest Classifier Model

# %%
# Random Forest Classifier

rf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', n_jobs=-1, random_state=42)

# Train model

rf.fit(X_train, y_train)

# Prediction

yhat_rf = rf.predict(X_test)
yproba_rf = rf.predict_proba(X_test)[:, 1]

# Performance

result_rf = pd.DataFrame([{
    "Model": "Random Forest Classifier",
    "Accuracy": accuracy_score(y_test, yhat_rf),
    "Kappa Score": cohen_kappa_score(y_test, yhat_rf),
    "Recall": recall_score(y_test, yhat_rf),
    "F1-Score": f1_score(y_test, yhat_rf),
    "Precision Score": precision_score(y_test, yhat_rf),
    "ROC AUC Score": roc_auc_score(y_test, yproba_rf)
}])

# Classification Report

print(classification_report(y_test, yhat_rf))

display(result_rf)

# Feature Importance

importance_rf = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Top 10 features

display(importance_rf.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_rf, normalize=False, figsize=(8, 8))


# %% [markdown]
# ### B.10.1.1. Random Forest — Cross-Validation

# %%
# Cross-Validation configuration

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

scoring = {
    'accuracy': 'accuracy',
    'kappa': make_scorer(cohen_kappa_score),
    'recall': 'recall',
    'f1': 'f1',
    'precision': 'precision',
    'roc_auc': 'roc_auc'
}

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy(estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# Random Forest estimator inside Cross-Validation

rf_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42, n_jobs=1)

# Pipeline: Boruta + Random Forest

rf_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('classifier', rf_estimator_cv)
])

# Run Random Forest - Cross-Validation

rf_cv = cross_validate(rf_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=-1, return_estimator=True)


# %% [markdown]
# ### B.10.1.2. Random Forest — Cross-Validation Performance

# %%
# Random Forest - CV Performance

cv_result_rf = pd.DataFrame({'Model Name': 
    ['Random Forest Classifier'],
    'Average Accuracy CV': [f"{np.mean(rf_cv['test_accuracy']):.4f} +/- {np.std(rf_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(rf_cv['test_kappa']):.4f} +/- {np.std(rf_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(rf_cv['test_recall']):.4f} +/- {np.std(rf_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(rf_cv['test_f1']):.4f} +/- {np.std(rf_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(rf_cv['test_precision']):.4f} +/- {np.std(rf_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(rf_cv['test_roc_auc']):.4f} +/- {np.std(rf_cv['test_roc_auc']):.4f}"]
})

display(cv_result_rf)


# %% [markdown]
# ### B.10.1.3. Feature Importance — Random Forest — Cross-Validation

# %%
# 8.2 Feature Importance — Cross-Validation
# Feature Importance across the 10 folds

fold_importances = []

for estimator in rf_cv['estimator']:

    boruta_fold = estimator.named_steps['boruta']
    rf_fold = estimator.named_steps['classifier']

    selected_mask = boruta_fold.support_

    fold_importance = pd.Series(
        0.0,
        index=X_train_all.columns
    )

    fold_importance.loc[
        X_train_all.columns[selected_mask]
    ] = rf_fold.feature_importances_

    fold_importances.append(fold_importance)

# Combine feature importance from all folds

importance_rf_cv = pd.DataFrame(fold_importances)

cv_feature_importance_rf = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_rf_cv.mean().values,
    'Importance Std': importance_rf_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_rf.head(10).round(5))

# %% [markdown]
# ### B.10.1.4. Classification Report and Confusion Matrix — Random Forest — Cross-Validation

# %%
# Out-of-fold predictions

yhat_rf_cv = cross_val_predict(rf_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=-1)

# Classification Report

print(classification_report(y_train, yhat_rf_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_rf_cv, normalize=False, figsize=(8, 8))


# %% [markdown]
# ## B.10.2. Extra Trees Classifier Model

# %%
# Model
et = ExtraTreesClassifier(n_estimators=100, max_depth=6, class_weight='balanced', n_jobs=-1, random_state=42)

# Train model
et.fit(X_train, y_train)

# Prediction
yhat_et = et.predict(X_test)
yproba_et = et.predict_proba(X_test)[:, 1]

# Performance

result_et = pd.DataFrame([{
    "Model": "Extra Trees Classifier",
    "Accuracy": accuracy_score(y_test, yhat_et),
    "Kappa Score": cohen_kappa_score(y_test, yhat_et),
    "Recall": recall_score(y_test, yhat_et),
    "F1-Score": f1_score(y_test, yhat_et),
    "Precision Score": precision_score(y_test, yhat_et),
    "ROC AUC Score": roc_auc_score(y_test, yproba_et)
}])

# Classification report
print(classification_report(y_test, yhat_et))

display(result_et)

# Feature Importance

importance_et = pd.Series(et.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Top 10 features

display(importance_et.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_et, normalize=False, figsize=(8, 8))

# %% [markdown]
# ### B.10.2.1. Extra Trees — Cross-Validation

# %%
# Extra Trees - Cross-Validation

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy(estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# Extra Trees estimator inside Cross-Validation

et_estimator_cv = ExtraTreesClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42, n_jobs=1)

# Pipeline: Boruta + Extra Trees

et_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('classifier', et_estimator_cv)
])

# Run Extra Trees - Cross-Validation

et_cv = cross_validate( et_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=1, return_estimator=True)

# %% [markdown]
# ### B.10.2.2. Extra Trees — Cross-Validation Performance

# %%
# Extra Trees - CV Performance

cv_result_et = pd.DataFrame({
    'Model Name': ['Extra Trees Classifier'],
    'Average Accuracy CV': [f"{np.mean(et_cv['test_accuracy']):.4f} +/- {np.std(et_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(et_cv['test_kappa']):.4f} +/- {np.std(et_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(et_cv['test_recall']):.4f} +/- {np.std(et_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(et_cv['test_f1']):.4f} +/- {np.std(et_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(et_cv['test_precision']):.4f} +/- {np.std(et_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(et_cv['test_roc_auc']):.4f} +/- {np.std(et_cv['test_roc_auc']):.4f}"]
})

display(cv_result_et)

# %% [markdown]
# ### B.10.2.3. Feature Importance — Extra Trees — Cross-Validation

# %%
# Feature Importance across the 10 folds

fold_importances_et = []

for estimator in et_cv['estimator']:

    boruta_fold = estimator.named_steps['boruta']
    et_fold = estimator.named_steps['classifier']

    selected_mask = boruta_fold.support_

    fold_importance = pd.Series(
        0.0,
        index=X_train_all.columns
    )

    fold_importance.loc[
        X_train_all.columns[selected_mask]
    ] = et_fold.feature_importances_

    fold_importances_et.append(fold_importance)

# Combine feature importance from all folds

importance_et_cv = pd.DataFrame(fold_importances_et)

cv_feature_importance_et = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_et_cv.mean().values,
    'Importance Std': importance_et_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_et.head(10).round(5))

# %% [markdown]
# ### B.10.2.4. Classification Report and Confusion Matrix — Extra Trees — Cross-Validation

# %%
# Out-of-fold predictions

yhat_et_cv = cross_val_predict(et_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=1)

# Classification Report

print(classification_report(y_train, yhat_et_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_et_cv, normalize=False, figsize=(8, 8))

# %% [markdown]
# ## B.10.3.  LGBM Classifier Model

# %%
# Model

lgbm = LGBMClassifier(n_jobs=-1, class_weight='balanced', importance_type='gain', verbosity=-1,random_state=42)

# Train model

lgbm.fit(X_train, y_train)

# Prediction

yhat_lgbm = lgbm.predict(X_test)
yproba_lgbm = lgbm.predict_proba(X_test)[:, 1]

# Performance

result_lgbm = pd.DataFrame([{
    "Model": "LGBM Classifier",
    "Accuracy": accuracy_score(y_test, yhat_lgbm),
    "Kappa Score": cohen_kappa_score(y_test, yhat_lgbm),
    "Recall": recall_score(y_test, yhat_lgbm),
    "F1-Score": f1_score(y_test, yhat_lgbm),
    "Precision Score": precision_score(y_test, yhat_lgbm),
    "ROC AUC Score": roc_auc_score(y_test, yproba_lgbm)
}])

# Classification report

print(classification_report(y_test, yhat_lgbm))

display(result_lgbm)

# Feature Importance

importance_lgbm = pd.Series(lgbm.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Top 10 features

display(importance_lgbm.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_lgbm, normalize=False, figsize=(8, 8))

# %% [markdown]
# ### B.10.3.1. LGBM — Cross-Validation

# %%
# LightGBM - Cross-Validation

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy(estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# LightGBM estimator inside Cross-Validation

lgbm_estimator_cv = LGBMClassifier(class_weight='balanced', importance_type='gain', verbosity=-1, random_state=42, n_jobs=1)

# Pipeline: Boruta + LightGBM

lgbm_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('classifier', lgbm_estimator_cv)
])

# Run LightGBM - Cross-Validation

lgbm_cv = cross_validate(lgbm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=1, return_estimator=True)

# %% [markdown]
# ### B.10.3.2. LGBM — Cross-Validation Performance

# %%
# LightGBM - CV Performance

cv_result_lgbm = pd.DataFrame({
    'Model Name': ['LGBM Classifier'],
    'Average Accuracy CV': [f"{np.mean(lgbm_cv['test_accuracy']):.4f} +/- {np.std(lgbm_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(lgbm_cv['test_kappa']):.4f} +/- {np.std(lgbm_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(lgbm_cv['test_recall']):.4f} +/- {np.std(lgbm_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(lgbm_cv['test_f1']):.4f} +/- {np.std(lgbm_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(lgbm_cv['test_precision']):.4f} +/- {np.std(lgbm_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(lgbm_cv['test_roc_auc']):.4f} +/- {np.std(lgbm_cv['test_roc_auc']):.4f}"]
})

display(cv_result_lgbm)

# %% [markdown]
# ### B.10.3.3. Feature Importance — LGBM — Cross-Validation

# %%
# Feature Importance across the 10 folds

fold_importances_lgbm = []

for estimator in lgbm_cv['estimator']:

    boruta_fold = estimator.named_steps['boruta']
    lgbm_fold = estimator.named_steps['classifier']

    selected_mask = boruta_fold.support_

    fold_importance = pd.Series(
        0.0,
        index=X_train_all.columns
    )

    fold_importance.loc[
        X_train_all.columns[selected_mask]
    ] = lgbm_fold.feature_importances_

    fold_importances_lgbm.append(fold_importance)

# Combine feature importance from all folds

importance_lgbm_cv = pd.DataFrame(fold_importances_lgbm)

cv_feature_importance_lgbm = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_lgbm_cv.mean().values,
    'Importance Std': importance_lgbm_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_lgbm.head(10).round(5))

# %% [markdown]
# ### B.10.3.4. Classification Report and Confusion Matrix — LGBM — Cross-Validation

# %%
# Out-of-fold predictions

yhat_lgbm_cv = cross_val_predict(lgbm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=1)

# Classification Report

print(classification_report(y_train, yhat_lgbm_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_lgbm_cv, normalize=False, figsize=(8, 8))

# %% [markdown]
# ## B.10.4.  Support Vector Machine Classifier Model

# %%
# Model

svm = Pipeline([('scaler', StandardScaler()), ('classifier', SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42))])

# Train model

svm.fit(X_train, y_train)

# Prediction

yhat_svm = svm.predict(X_test)
yproba_svm = svm.predict_proba(X_test)[:, 1]

# Performance

result_svm = pd.DataFrame([{
    "Model": "Support Vector Machine",
    "Accuracy": accuracy_score(y_test, yhat_svm),
    "Kappa Score": cohen_kappa_score(y_test, yhat_svm),
    "Recall": recall_score(y_test, yhat_svm),
    "F1-Score": f1_score(y_test, yhat_svm),
    "Precision Score": precision_score(y_test, yhat_svm),
    "ROC AUC Score": roc_auc_score(y_test, yproba_svm)
}])

# Classification Report

print(classification_report(y_test, yhat_svm))

display(result_svm)

# Feature Importance using Permutation Importance

perm_svm = permutation_importance(svm, X_test, y_test, scoring='f1', n_repeats=10, random_state=42, n_jobs=-1)
importance_svm = pd.Series(perm_svm.importances_mean, index=X_test.columns).sort_values(ascending=False)

# Top 10 features

display(importance_svm.head(10))

# Confusion Matrix

mt.plot_confusion_matrix(y_test, yhat_svm, normalize=False, figsize=(8, 8))

# %% [markdown]
# ### B.10.4.1. Support Vector Machine — Cross-Validation

# %%
# SVM - Cross-Validation

# Boruta estimator inside Cross-Validation

boruta_estimator_cv = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced_subsample', random_state=42, n_jobs=1)

boruta_selector_cv = BorutaPy( estimator=boruta_estimator_cv, n_estimators='auto', verbose=0, random_state=42, max_iter=50)

# SVM estimator inside Cross-Validation

svm_estimator_cv = SVC( kernel='rbf', class_weight='balanced', probability=True, random_state=42)

# Pipeline: Boruta + StandardScaler + SVM

svm_pipeline = Pipeline([
    ('boruta', boruta_selector_cv),
    ('scaler', StandardScaler()),
    ('classifier', svm_estimator_cv)
])

# Run SVM - Cross-Validation

svm_cv = cross_validate(svm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, scoring=scoring, n_jobs=1, return_estimator=True)

# %% [markdown]
# ### B.10.4.2. Support Vector machine — Cross-Validation Performance

# %%
# SVM - CV Performance

cv_result_svm = pd.DataFrame({
    'Model Name': ['Support Vector Machine'],
    'Average Accuracy CV': [f"{np.mean(svm_cv['test_accuracy']):.4f} +/- {np.std(svm_cv['test_accuracy']):.4f}"],
    'Average Kappa CV': [f"{np.mean(svm_cv['test_kappa']):.4f} +/- {np.std(svm_cv['test_kappa']):.4f}"],
    'Average Recall CV': [f"{np.mean(svm_cv['test_recall']):.4f} +/- {np.std(svm_cv['test_recall']):.4f}"],
    'Average F1 CV': [f"{np.mean(svm_cv['test_f1']):.4f} +/- {np.std(svm_cv['test_f1']):.4f}"],
    'Average Precision CV': [f"{np.mean(svm_cv['test_precision']):.4f} +/- {np.std(svm_cv['test_precision']):.4f}"],
    'Average ROC AUC CV': [f"{np.mean(svm_cv['test_roc_auc']):.4f} +/- {np.std(svm_cv['test_roc_auc']):.4f}"]
})

display(cv_result_svm)

# %% [markdown]
# ### B.10.4.3. Feature Importance — Support Vector Machine — Cross-Validation

# %%
# Feature Importance across the 10 folds

fold_importances_svm = []

X_train_array = X_train_all.to_numpy()

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_array, y_train)):

    # Validation data for this fold

    X_val_fold = X_train_array[val_idx]
    y_val_fold = y_train.iloc[val_idx]

    # Retrieve fitted Pipeline from Cross-Validation

    svm_fold = svm_cv['estimator'][fold]

    # Permutation Importance

    perm_svm_fold = permutation_importance(svm_fold, X_val_fold, y_val_fold, scoring='f1', n_repeats=10, random_state=42, n_jobs=1
)

    # Store feature importance

    fold_importance = pd.Series(
        perm_svm_fold.importances_mean,
        index=X_train_all.columns
    )

    fold_importances_svm.append(fold_importance)

# Combine feature importance from all folds

importance_svm_cv = pd.DataFrame(fold_importances_svm)

cv_feature_importance_svm = pd.DataFrame({
    'Feature': X_train_all.columns,
    'Importance Mean': importance_svm_cv.mean().values,
    'Importance Std': importance_svm_cv.std().values
}).sort_values(
    by='Importance Mean',
    ascending=False
)

display(cv_feature_importance_svm.head(10).round(5))

# %% [markdown]
# ### B.10.4.4. Classification Report and Confusion Matrix — Support Vector Machine — Cross-Validation

# %%
# Out-of-fold predictions

yhat_svm_cv = cross_val_predict(svm_pipeline, X_train_all.to_numpy(), y_train, cv=cv, n_jobs=1)

# Classification Report

print(classification_report(y_train, yhat_svm_cv))

# Confusion Matrix

mt.plot_confusion_matrix(y_train, yhat_svm_cv, normalize=False, figsize=(8, 8))

# %% [markdown]
# ## B.10.5. Performance Comparison

# %% [markdown]
# ### B.10.5.1. Performance Comparison Models

# %%
performance = pd.concat([result_et, result_lgbm, result_rf, result_svm], ignore_index=True)

metrics = ['Accuracy', 'Kappa Score', 'Recall', 'F1-Score', 'Precision Score', 'ROC AUC Score']

for metric in metrics:
    display(Markdown(f"### Sorted by {metric}"))
    display(performance.sort_values(metric, ascending=False))

# %% [markdown]
# ### B.10.5.2. Performance Comparison Models - Cross Validation

# %%
performance = pd.concat([cv_result_et, cv_result_lgbm, cv_result_rf, cv_result_svm], ignore_index=True)

metrics = ['Average Accuracy CV', 'Average Kappa CV', 'Average Recall CV', 'Average F1 CV', 'Average Precision CV', 'Average ROC AUC CV']

for metric in metrics:
    display(Markdown(f"### Sorted by {metric}"))
    display(performance.sort_values(metric, ascending=False))

# %% [markdown]
# ## B.10.6. ML Model B – Performance Evaluation and Key Findings

# %% [markdown]
# 1. Model Performance
# 
# Four classification models were evaluated using a holdout test set and stratified cross-validation: Random Forest, Extra Trees, LightGBM, and Support Vector Machine.
# 
# Following the removal of target-related and leakage-prone features, model performance decreased substantially compared with ML Model A.
# 
# During cross-validation, Random Forest achieved the strongest overall balance between classification metrics, with a ROC AUC of 70.48%, F1-score of 19.10%, and Recall of 67.26%.
# 
# SVM achieved the highest Recall at 79.06%, indicating a greater ability to identify positive cases, although this came at the cost of lower Precision and overall classification performance.
# 
# LightGBM achieved the highest Accuracy at 74.73%, but its Recall was considerably lower at 37.57%, indicating that it missed a larger proportion of positive cases.
# 
# Extra Trees also achieved relatively high Recall at 73.82%, but presented lower Precision and F1-score.
# 
# Overall, the results indicate limited predictive discrimination across the evaluated models, with no classifier demonstrating sufficiently strong performance to support reliable real-world fraud prediction.
# 
# 2. Feature Selection and Importance
# 
# Boruta feature selection identified three relevant features:
# 
# items_delivered
# 
# order_amount
# 
# driver_age
# 
# Feature importance analysis showed that the models relied primarily on these variables.
# 
# For Random Forest, the most influential features were:
# 
# items_delivered: 55.52%
# 
# order_amount: 25.79%
# 
# driver_age: 18.69%
# 
# Extra Trees showed a similar pattern, with items_delivered accounting for approximately 74.31% of total importance.
# 
# LightGBM also identified order_amount, items_delivered, and driver_age as its primary features.
# 
# These results indicate that the models relied heavily on a limited number of features, with items_delivered representing the most influential variable across multiple classifiers.
# 
# 3. Model Performance and Class Imbalance
# 
# The target variable is highly imbalanced, with approximately 6.54% positive cases and 93.46% negative cases.
# 
# Therefore, Accuracy alone is not an appropriate measure of model effectiveness.
# 
# Although LightGBM achieved the highest Accuracy, its relatively low Recall indicates that a considerable proportion of positive cases were not identified.
# 
# Conversely, SVM achieved the highest Recall but generated a large number of false-positive classifications, resulting in low Precision.
# 
# Across the evaluated models, positive-class Precision remained approximately 10–11%, compared with a baseline positive prevalence of 6.54%.
# 
# This represents only a modest improvement over the target's baseline prevalence and indicates that the models would still generate a substantial number of false-positive alerts.
# 
# 4. Limitations and Interpretation
# 
# ML Model B was developed after removing features directly related to the synthetic target and identified as potential sources of target leakage.
# 
# The revised feature set included operational, customer, driver, and order-related information intended to provide a more realistic evaluation of predictive capability.
# 
# However, the results indicate that the available data does not provide sufficient predictive capability to support robust fraud prediction.
# 
# Furthermore, the dataset lacks detailed product-level information, including the characteristics, categories, and prices of all ordered, delivered, and missing products.
# 
# The target variable remains a synthetic fraud target based on predefined operational and financial thresholds rather than confirmed fraudulent activity.
# 
# Therefore, the results should be interpreted as an evaluation of the models' ability to classify patterns defined by the synthetic target, rather than validated detection of actual fraud.
# 
# 5. Conclusion
# 
# ML Model B provided a more realistic assessment of Machine Learning predictive capability by removing target-related and leakage-prone features.
# 
# The resulting performance was substantially lower than ML Model A, with moderate discrimination and limited precision across the evaluated classifiers. The findings indicate insufficient predictive capability to support reliable fraud prediction using the current feature set.
# 
# Random Forest provided the strongest overall balance of metrics, while SVM achieved the highest Recall at the cost of increased false-positive classifications.
# 
# The analysis also highlighted limitations in the available dataset, particularly the absence of confirmed fraud labels and the limited availability of detailed product-level and delivery-related information.
# 
# ML Model B therefore demonstrates the importance of leakage prevention and realistic feature selection, while highlighting the need for richer data to support future fraud prediction initiatives.

# %% [markdown]
# # 11.0 Comparing Fraud Risk Framework, ML Model A and ML Model B

# %% [markdown]
# ## 11.1. Comparative Evaluation of Risk Assessment Approaches

# %% [markdown]
# The project evaluated three approaches to identifying and assessing delivery-related fraud risk, each addressing a different analytical objective.
# 
# Fraud Risk Score Framework: Identifies and prioritizes high-risk operational and financial segments using aggregated statistical indicators, supporting risk-based monitoring and investigation.
# 
# ML Model A: Evaluates the ability of classification algorithms to reproduce the synthetic fraud target using the available features, including variables directly related to its definition.
# 
# ML Model B: Evaluates whether Machine Learning can identify patterns associated with the synthetic target using a restricted feature set, after removing target-related and leakage-prone variables.
# 
# The three approaches were evaluated according to their methodology, analytical capabilities, results, limitations, and potential business applicability.
# 
# 
# Approach	        -   Primary Question
# 
# Fraud Risk Score Framework	-   Where should the business prioritize its attention based on relative risk?
# 
# ML Model A	            -   Can Machine Learning reproduce the synthetic target using all available features?
# 
# ML Model B	            -   Can Machine Learning identify predictive patterns after removing target-related features?

# %% [markdown]
# ### 11.1.1 Fraud Risk Score Framework

# %% [markdown]
# Question:
# 
# Which operational, customer, driver, time, or product segments present a relatively higher risk and should receive greater attention?
# 
# Purpose:
# 
# Identify and prioritize high-risk segments based on aggregated operational and financial indicators.
# 
# The Framework uses indicators such as incidence rate, weighted missing items, revenue loss and order volume, combined in one score.
# 
# Output:
# 
# - Risk Score
# - Risk Level
# - Risk ranking
# - High-risk segments
# - Operational and financial insights
# 
# Business objective:
# 
# Support operational decision-making by identifying where monitoring, preventive controls, or investigations should be prioritized.

# %% [markdown]
# ### 11.1.2 ML Model A

# %% [markdown]
# Question:
# 
# Can Machine Learning models reproduce the synthetic fraud target using the available features, including variables directly related to the target definition?
# 
# Purpose:
# 
# Evaluate the ability of different classification algorithms to learn and reproduce the synthetic fraud flag created from operational and financial criteria.
# 
# The model used features directly related to the target definition, such as:
# 
# - missing_rate
# - revenue_loss_rate
# - revenue_loss
# - items_missing
# - missing_flag
# - risk_score_0_100
# 
# Output:
# 
# - Predicted fraud class
# - Classification metrics
# - Feature importance
# - Model comparison
# 
# Business/analytical objective:
# 
# Establish an initial Machine Learning baseline and investigate the predictive performance achievable using the available features.
# 
# Important outcome:
# 
# The experiment achieved exceptionally high performance but revealed target leakage, meaning that the results primarily reflected the model's ability to reproduce the target-generation criteria rather than independently detect fraud.

# %% [markdown]
# ### 11.1.3. ML Model B

# %% [markdown]
# Question:
# 
# Can Machine Learning identify patterns associated with the synthetic fraud target using features that are less directly related to its definition?
# 
# Purpose:
# 
# Evaluate the predictive capability of Machine Learning after removing target-related and leakage-prone features.
# 
# The experiment used a more restricted feature set, including available operational, customer, driver and order-related information.
# 
# Output:
# - Predicted fraud class
# - Classification metrics
# - Feature selection
# - Feature importance
# - Model comparison
# 
# Business/analytical objective:
# 
# Investigate whether the available data provides sufficient predictive capability to support fraud-risk prediction.
# 
# Important outcome:
# 
# Performance decreased significantly after removing leakage-prone features. The results indicated limited predictive capability and highlighted the limitations of the available dataset.

# %% [markdown]
# ## 11.2. Comparative Methodology and Results

# %% [markdown]
# Three approaches were evaluated to investigate delivery-related fraud risk, each with a different analytical objective.
# 
# Fraud Risk Score Framework used aggregated operational and financial indicators, normalization, weighted scoring, and relative risk classification to identify and prioritize high-risk segments. The framework highlighted different risk dimensions, including operational volume, financial exposure, delivery timing, and driver-related factors. Its main contribution was supporting risk prioritization without requiring a predefined synthetic fraud target.
# 
# ML Model A evaluated the ability of classification algorithms to reproduce the synthetic fraud target using the available features, including variables directly related to its definition. The models achieved near-perfect performance; however, feature importance analysis revealed substantial target leakage. Consequently, the results primarily demonstrated the models' ability to reproduce the target-generation criteria rather than independently predict fraudulent activity.
# 
# ML Model B was developed to provide a more realistic assessment by removing direct target-related and leakage-prone features. Performance decreased substantially, with the models demonstrating limited predictive capability. Random Forest achieved the strongest overall balance of metrics, while SVM achieved the highest Recall at the cost of increased false-positive classifications. Feature selection identified items_delivered, order_amount, and driver_age as the primary features.
# 
# Overall, the three approaches provided complementary insights. The Fraud Risk Score Framework identified and prioritized relatively high-risk segments, ML Model A demonstrated the impact of target leakage on classification performance, and ML Model B provided a more realistic assessment of the predictive capability of the available dataset.
# 
# The results indicate that, although Machine Learning was investigated as a potential improvement over the statistical risk framework, the available data did not demonstrate sufficient predictive capability to support reliable real-world fraud prediction.

# %% [markdown]
# ## 11.3. What Each Approach Revealed
# 
# What did each approach help us understand about delivery-related fraud risk?

# %% [markdown]
# ### 11.3.1. Fraud Risk Score Framework

# %% [markdown]
# The framework revealed that delivery-related risk is not driven by a single factor. Different segments presented distinct risk patterns, particularly in terms of operational frequency and financial exposure.
# 
# - Supermarket items represented the majority of missing-item incidents, indicating a significant operational problem.
# 
# - Electronics represented a smaller proportion of missing incidents but substantially higher financial losses per incident.
# 
# - Certain operational segments, such as delivery periods and driver-related characteristics, showed higher relative risk scores.
# 
# Key insight: Operational volume and financial impact represent different dimensions of risk and should be evaluated separately.

# %% [markdown]
# ### 11.3.2. ML Model A

# %% [markdown]
# ML Model A revealed that the synthetic fraud target could be reproduced almost perfectly when features directly related to its definition were available.
# 
# However, the analysis also demonstrated the impact of target leakage, where models learn the criteria used to create the target rather than independent patterns associated with fraud.
# 
# Key insight: High predictive performance does not necessarily indicate meaningful predictive capability when the model relies on information directly related to the target definition.

# %% [markdown]
# ### 11.3.3. ML Model B

# %% [markdown]
# ML Model B revealed that the available dataset provided limited predictive capability once direct and leakage-prone features were removed.
# 
# The results also highlighted the limitations of the dataset, including the lack of confirmed fraud labels and insufficient detailed information about ordered, delivered, and missing products.
# 
# Key insight: Removing leakage provided a more realistic assessment of the dataset's predictive potential, revealing that the available information was insufficient to reliably predict fraud.

# %% [markdown]
# ### 11.3.4. Overall Conclusion

# %% [markdown]
# The Fraud Risk Score Framework revealed distinct dimensions of delivery-related risk, highlighting the difference between operational frequency and financial exposure. It provided useful insights for prioritizing high-risk segments and identifying areas requiring operational attention.
# 
# ML Model A demonstrated that Machine Learning could reproduce the synthetic fraud target with near-perfect performance when target-related features were included. However, this exposed the impact of target leakage and showed that high performance did not necessarily represent independent fraud prediction.
# 
# ML Model B provided a more realistic assessment of predictive capability after removing direct and leakage-prone features. The results demonstrated limited predictive capability and highlighted important data limitations that restrict the reliability of fraud prediction.
# 
# Overall, the approaches provided complementary insights: the Fraud Risk Score Framework supported risk prioritization, ML Model A exposed the impact of target leakage, and ML Model B assessed the limitations of the available data for predictive modelling.

# %% [markdown]
# ## 11.4. Business Applicability
# 
# How could each approach be applied in a real business environment?

# %% [markdown]
# ### 11.4.1. Fraud Risk Score Framework

# %% [markdown]
# The Fraud Risk Score Framework could be applied as a business intelligence and operational prioritization tool.
# 
# It could help operations teams:
# 
# - Prioritize segments with higher relative risk.
# - Identify operational areas requiring investigation or process improvements.
# - Allocate resources toward areas with greater operational frequency or financial exposure.
# - Monitor changes in risk patterns over time.
# - Support explainable, data-driven decision-making.
# 
# Practical application: Use the framework to identify where operational controls, audits, or preventive measures should receive greater attention.

# %% [markdown]
# ### 11.4.2. ML Model A

# %% [markdown]
# ML Model A has limited practical applicability in its current form because its near-perfect performance was largely driven by target leakage.
# 
# Although it demonstrates the potential of Machine Learning to reproduce the synthetic fraud classification criteria, it cannot be considered a reliable fraud prediction solution.
# 
# Practical application: Primarily serves as an experimental baseline to demonstrate the importance of feature selection, target definition, and leakage prevention in predictive modelling.

# %% [markdown]
# ### 11.4.3. ML Model B

# %% [markdown]
# ML Model B could potentially support future fraud investigation and risk detection initiatives, but its current performance is insufficient for operational deployment.
# 
# Its results suggest that additional data and improved target definition would be necessary before developing a reliable predictive solution.
# 
# Potential future applications include:
# - Supporting the prioritization of suspicious orders for investigation.
# - Identifying patterns that may require additional operational controls.
# - Integrating richer product-level, delivery, and customer information.
# - Developing models using confirmed fraud cases rather than synthetic labels.
# 
# Practical application: A foundation for future predictive modelling research rather than a deployable fraud detection system.

# %% [markdown]
# ### 11.4.4. Overall Conclusion

# %% [markdown]
# The Fraud Risk Score Framework demonstrated the strongest immediate business applicability, as it provides an explainable approach to prioritizing operational and financial risk segments without requiring confirmed fraud labels.
# 
# ML Model A is primarily useful as an experimental baseline, demonstrating how target leakage can produce misleadingly high predictive performance.
# 
# ML Model B demonstrated that the available data provides limited predictive capability for reliable fraud prediction. Although it represents a more realistic Machine Learning assessment than ML Model A, its performance and the limitations of the available dataset prevent its use as a reliable operational solution.
# 
# Therefore, the Fraud Risk Score Framework is currently the most practical approach for supporting business decisions, while Machine Learning remains a potential future solution requiring improved data quality, confirmed fraud labels, and further model development.

# %% [markdown]
# ## 11.5. Final Recommendation

# %% [markdown]
# Based on the results of the three approaches, the Fraud Risk Score Framework represents the most practical solution for the current dataset and business context.
# 
# It provides an explainable and actionable method for identifying and prioritizing relatively high-risk operational and financial segments, supporting investigation and preventive actions without requiring confirmed fraud labels.
# 
# ML Model A demonstrated the potential of Machine Learning to reproduce the synthetic target, but its near-perfect performance was affected by target leakage, making it unsuitable for reliable fraud prediction.
# 
# ML Model B provided a more realistic assessment of predictive capability. However, its results indicated that the available data was insufficient to support reliable fraud classification.
# 
# Therefore, the recommendation is to retain the Fraud Risk Score Framework as the current risk prioritization approach while treating Machine Learning as a future development opportunity.
# 
# Further improvements should focus on obtaining confirmed fraud labels, richer product-level and delivery information, and features available at the actual prediction time. These improvements would provide a stronger foundation for developing and evaluating a reliable predictive model.
# 
# Ultimately, Machine Learning should only replace or complement the existing framework if future experiments demonstrate measurable improvements in predictive performance, operational effectiveness, and business value.

# %% [markdown]
# ## 11.6. Project Evolution & Future Direction

# %% [markdown]
# ### 11.6.1. Project Evolution

# %% [markdown]
# Stage 1 -  Exploratory Data Analysis (EDA)
# 
# Conducted exploratory analysis of historical delivery data to understand the dataset, identify patterns and trends, investigate business hypotheses, and examine operational and financial factors associated with missing items. The analysis was further extended during the Machine Learning phase to examine the synthetic target and support the modelling process.
# 
# Stage 2 — Fraud Risk Score Framework
# 
# Developed a statistical risk framework using operational indicators, missing-item metrics, financial impact, and order volume to identify and prioritize relatively high-risk segments.
# 
# Stage 3 — Synthetic Target Creation
# 
# Created a synthetic fraud target to enable supervised Machine Learning experimentation in the absence of confirmed fraud labels.
# 
# Stage 4 — ML Model A
# 
# Evaluated the algorithms' ability to reproduce the synthetic target using the available features. Performance was extremely high, but target leakage was identified.
# 
# Stage 5 — ML Model B
# 
# Removed target-related and leakage-prone features and evaluated predictive capability using a restricted feature set. Performance decreased significantly.
# 
# Stage 6 — Critical Evaluation
# 
# Concluded that the available data was insufficient to demonstrate reliable fraud prediction capability and identified the additional information required for future model development.

# %% [markdown]
# ### 11.6.2. Final Synthesis

# %% [markdown]
# Exploratory Data Analysis (EDA)
# 
# Identified historical patterns, tested business hypotheses, and revealed operational and financial insights.
# 
# Fraud Risk Score Framework
# 
# Identified and prioritized relatively high-risk segments.
# 
# ML Model A
# 
# Demonstrated the impact of target leakage.
# 
# ML Model B
# 
# Evaluated predictive capability after removing leakage-prone features.
# 
# Final Recommendation
# 
# Use the Fraud Risk Score Framework today; improve the data before pursuing reliable Machine Learning prediction.

# %% [markdown]
# ### 11.6.3. Future Direction

# %% [markdown]
# Future development should focus on improving the quality and granularity of the available data, particularly through confirmed fraud labels and more detailed information about ordered, delivered, and missing products.
# 
# Additional features should also be evaluated based on their availability at the actual prediction time to ensure that future models can support realistic operational decisions.
# 
# With these improvements, Machine Learning could be revisited as a potential complement to the Fraud Risk Score Framework, with its value assessed through predictive performance, operational effectiveness, and measurable business impact.


