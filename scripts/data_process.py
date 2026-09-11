from scipy.io import arff
import pandas as pd
import numpy as np

# Extract data and metadata from raw arff dataset
raw_data, meta = arff.loadarff('/Users/edmundzhou/Documents/Projects/Econometrics/Credit_Assessment/data/raw/raw_dataset.arff')

# Load into Dataframe
data = pd.DataFrame(raw_data)

# Convert 'byte' strings
for col in data.columns:
    if data[col].dtype == object:
        data[col] = data[col].str.decode('utf-8')

data = data.replace({
    # '<0' '0<=X<200' 'no checking' '>=200'
    'checking_status': {'no_checking': 'No_Account'}, 
    'credit_history': {'critical/other existing credit': 'Critical_Credit', 
                       'existing paid': 'Paid_Existing', 
                       'delayed previously': 'Delayed_Paid_Previous', 
                       'no credits/all paid': 'Balanced_Paid_Off', 
                       'all paid': 'Paid_Off'}, 
    'purpose': {'radio/tv':'News_Equipment', 
                'education': 'Education', 
                'furniture/equipment': 'Furniture_Equipment', 
                'new car': 'Car_New', 
                'used car': 'Car_Old', 
                'business': 'Business', 
                'domestic appliance': 'Household_Applicance', 
                'repairs': 'Repair', 
                'other': 'Other', 
                'retraining': 'Education_Retraining'},
    # 'no known savings' '<100' '500<=X<1000' '>=1000' '100<=X<500'
    'savings_status': {'no known savings': 'No_Account'}, 
    # '>=7' '1<=X<4' '4<=X<7' 'unemployed' '<1'
    'employment': {'unemployed': 'Unemployed'},
    # Females Group relationship status differently than Males, disregard relationship status and consider Gender
    'personal_status': {'male single': 'Male', 
                        'female div/dep/mar': 'Female', 
                        'male div/sep': 'Male', 
                        'male mar/wid': 'Male'}, 
    'other_parties': {'none': 'No_Other_Parties', 
                      'guarantor': 'Gurrantor', 
                      'co applicant': 'Co_Applicant'},
    'property_magnitude': {'real estate': 'Real_Estate', 
                           'life insurance': 'Insurance_Life', 
                           'no known property': 'Unknown_Properties', 
                           'car': 'Asset'}, 
    'other_payment_plans': {'none': 'No_Payment_Plans', 
                            'bank': 'Bank', 
                            'stores': 'Stores'}, 
    'housing': {'own': 'Owned', 
                'for free': 'Free', 
                'rent': 'Rental'}, 
    'job': {'skilled': 'Skilled_Resident',
            'unskilled resident': 'Unskilled_Resident', 
            'high qualif/self emp/mgmt': 'Qualified_Self_Resident',
            'unemp/unskilled non res': 'Unskilled_Non_Resident'}, 
    'own_telephone': {'yes': 'Yes', 'none': 'No'}, 
    'foreign_worker': {'yes': 'Yes', 'no': 'No'}, 
    'class': {'good': 'Good', 'bad': 'Bad'}
    })

# Export as .csv
data.to_csv('/Users/edmundzhou/Documents/Projects/Econometrics/Credit_Assessment/data/processed/processed_dataset.csv')