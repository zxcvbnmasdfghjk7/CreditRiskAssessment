#!/usr/bin/env python
# coding: utf-8

get_ipython().run_line_magic('load_ext', 'autoreload')
get_ipython().run_line_magic('autoreload', '2')


# Internal packages
from credit_assessment.dataset import clean_dataset
# Load libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss, accuracy_score, roc_curve, roc_auc_score


# Load 
data = clean_dataset()


# Setup Column Transformer object for encoding categorical variables.
encoding = ColumnTransformer(
    transformers = [
        ('t1_ordinal_encode', OrdinalEncoder(categories = [
            ['No_Account', '<0', '0<=X<200', '>=200'], 
            ['No_Account', '<100', '100<=X<500', '500<=X<1000', '>=1000'], 
            ['Unemployed', '<1', '1<=X<4', '4<=X<7', '>=7'], 
            [1, 2, 3, 4], 
            [1, 2, 3, 4]
            ]), ['checking_status', 
                 'savings_status', 
                 'employment', 
                 'installment_commitment', 
                 'existing_credits']),
        ('t2_onehot_encode', OneHotEncoder(sparse_output = False), ['credit_history', 
                                                                    'purpose', 
                                                                    'personal_status', 
                                                                    'other_parties', 
                                                                    'property_magnitude', 
                                                                    'other_payment_plans', 
                                                                    'housing', 
                                                                    'job', 
                                                                    'num_dependents', 
                                                                    'own_telephone', 
                                                                    'foreign_worker', 
                                                                    'gender']), 
        ('t3_log_transform', FunctionTransformer(
                        func = np.log1p, 
                        inverse_func = np.expm1, 
                        feature_names_out = 'one-to-one'), ['credit_amount'])
    ], remainder = 'passthrough'
)


# Setup pipeline to prevent data leakage.
pipeline = Pipeline([('encoding', encoding), 
                    ('fitting', LogisticRegression(max_iter=500, random_state = 37281))])


# Split
X = data.drop(columns = ['class'])
y = data['class']


# Train / Test 20% Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 47, stratify = y)


# Verify shape.
print(f"The dimension of training features: {X_train.shape}")
print(f"The dimension of testing features: {X_test.shape}")
print(f"The dimension of training target: {y_train.shape}")
print(f"The dimension of testing target: {y_test.shape}")


# View dataframe
data.head(n = 10)


# Fit X_train, y_train to pipeline
pipeline.fit(X_train, y_train)


# Get predictions
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)

# Print prediction metrics on performance.
print("Out-of-Sample Performance Metrics: ")
print(f"Accuracy Score - {accuracy_score(y_test, y_pred)}%")
print(f"Log-Loss Score - {log_loss(y_test, y_prob)}%")


# Plot ROC-AUC curve.
fig, ax = plt.subplots(figsize = (7, 5))

# Plot false positive rates against true positive rates.
fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1], pos_label = "Good")
auc = roc_auc_score(y_test, y_prob[:, 1])

sns.lineplot(x = fpr, y = tpr, label = f"Logistic (AUC = {auc:.2f})", ax = ax)
sns.lineplot(x = [0, 1], y = [0, 1], linestyle = "--", ax = ax)
ax.set_title("ROC curve for Logistic Classification")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

