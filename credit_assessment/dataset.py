# Load poackages
from sklearn.datasets import fetch_openml
from loguru import logger
import typer
from pathlib import Path
import pandas as pd
import duckdb

# Import Directories
from credit_assessment.config import DATA_RAW_DIR, DATA_PROCESSED_DIR

app = typer.Typer()

@app.command()
def download_raw():
    logger.info("Downloading credit-g from OpenML")
    # Download using fetch_openml function from scikit-learn.
    df = fetch_openml(data_id = 31, as_frame = True, parser = "auto")
    df = df.frame

    # Save to ~/raw/ directory.
    df.to_csv(DATA_RAW_DIR / "dataset.csv")
    logger.info(f"Saved as dataset.csv at '{DATA_RAW_DIR}'")
    # Free memory
    del(df)

@app.command()
def process(): 
    logger.info("Checking raw data is available....")
    if Path(DATA_RAW_DIR / "dataset.csv").is_file(): 
        logger.info("Detected 'dataset.csv'!")

        # Load into memory
        df = pd.read_csv(DATA_RAW_DIR / "dataset.csv", index_col = 0)

        # Seperate personal_status from sex.
        df['gender'] = df['personal_status'].str.split().str[0].str.capitalize()
        # Convert to category.
        df['gender'] = df['gender'].astype('category')

        # Rename categorical values
        df.replace({
            'checking_status': {
                'no checking': 'No_Account'
            }, 
            'credit_history': {
                'critical/other existing credit': 'Critical_Credit', 
                'existing paid': 'Paid_Existing', 
                'delayed previously': 'Delayed_Paid_Previous', 
                'no credits/all paid': 'Balanced_Paid_Off', 
                'all paid': 'Paid_Off'
            }, 
            'purpose': 
            {
                'radio/tv':'Communication_Equipment', 
                'education': 'Education', 
                'furniture/equipment': 'Furniture_Equipment', 
                'new car': 'Car_New', 
                'used car': 'Car_Old', 
                'business': 'Business', 
                'domestic appliance': 'Household_Applicance', 
                'repairs': 'Repair', 
                'other': 'Other', 
                'retraining': 'Education_Retraining'
            },
            'savings_status': {
                'no known savings': 'No_Account'
            }, 
            'employment': {
                'unemployed': 'Unemployed'
            },
            # Females Group relationship status differently than Males.
            'personal_status': {
                'male single': 'Single', 
                'female div/dep/mar': 'Divorced/Dependent/Married', 
                'male div/sep': 'Divorced/Seperated', 
                'male mar/wid': 'Married/Widow'
            }, 
            'other_parties': {
                'none': 'No_Other_Parties', 
                'guarantor': 'Gurrantor', 
                'co applicant': 'Co_Applicant'
            },
            'property_magnitude': {
                'real estate': 'Real_Estate', 
                'life insurance': 'Insurance_Life', 
                'no known property': 'Unknown_Properties', 
                'car': 'Asset'
            }, 
            'other_payment_plans': {
                'none': 'No_Payment_Plans', 
                'bank': 'Bank', 
                'stores': 'Stores'
            }, 
            'housing': {
                'own': 'Owned', 
                'for free': 'Free', 
                'rent': 'Rental'
            }, 
            'job': {
                'skilled': 'Skilled_Resident',
                'unskilled resident': 'Unskilled_Resident', 
                'high qualif/self emp/mgmt': 'Qualified_Self_Resident',
                'unemp/unskilled non res': 'Unskilled_Non_Resident'
            }, 
            'own_telephone': {
                'yes': 'Yes', 
                'none': 'No'
            }, 
            'foreign_worker': {
                'yes': 'Yes', 
                'no': 'No'
            }, 
            'class': {
                'good': 'Good', 
                'bad': 'Bad'
            }
        }, inplace = True)

        # Convert installment_commitment, residence_since, existing_credits and num_dependents to categorical, rather than numerical variables.
        df['installment_commitment'] = df['installment_commitment'].astype('category')
        df['residence_since'] = df['residence_since'].astype('category')
        df['existing_credits'] = df['existing_credits'].astype('category')
        df['num_dependents'] = df['num_dependents'].astype('category')

        # Print success
        logger.info("Successfully processed dataframe")
        logger.info("Saving to /data/processed/ as 'dataset.csv'")
        df.to_csv(DATA_PROCESSED_DIR / "dataset.csv", index = False)
        # Free memory
        del(df)
    else:  
        logger.error("Cannot find raw dataset.csv")

def clean_dataset() -> pd.DataFrame:
    if Path(DATA_PROCESSED_DIR / "dataset.csv").is_file(): 
        df = pd.read_csv(DATA_PROCESSED_DIR / "dataset.csv")

        # Convert installment_commitment, residence_since, existing_credits and num_dependents to categorical, rather than numerical variables.
        df['installment_commitment'] = df['installment_commitment'].astype('category')
        df['residence_since'] = df['residence_since'].astype('category')
        df['existing_credits'] = df['existing_credits'].astype('category')
        df['num_dependents'] = df['num_dependents'].astype('category')

        # Convert all strings to categorical variables.
        for col in df.columns:
            if df[col].dtype == 'str': 
                df[col] = df[col].astype('category')
        return df
    else:
        logger.error("No processed dataset exist!")
        return None

if __name__ == '__main__':
    app()
