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
        duckdb.read_csv(DATA_RAW_DIR / "dataset.csv")
        
    else:  
        logger.error("Cannot find raw dataset.csv")

def clean_dataset() -> pd.DataFrame:
    if Path(DATA_PROCESSED_DIR / "dataset.csv").is_file(): 
        return pd.read_csv(DATA_PROCESSED_DIR / "dataset.csv")
    else:
        logger.error("No processed dataset exist!")
        return None;

if __name__ == '__main__':
    app()
