import pandas as pd

def load_data(file_path):
    """Loads the medical data from a CSV file."""
    df = pd.read_csv(file_path)
    return df