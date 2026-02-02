"""
FILE 1: DATA LOADER
Purpose: Load CSV files and manage user transaction data
"""

import pandas as pd
import os
import glob
from typing import Dict


class DataLoader:
    """Handles loading and storing transaction data from CSV files"""
    
    def __init__(self, data_folder: str = 'data'):
        """
        Initialize the data loader
        
        Args:
            data_folder: Path to folder containing CSV files
        """
        self.data_folder = data_folder
        self.user_profiles = {}  # Will store: {user_name: DataFrame}
        
    def load_all_csv_files(self) -> Dict[str, pd.DataFrame]:
        """
        Load all CSV files from the data folder
        
        Returns:
            Dictionary with user_name as key and DataFrame as value
        """
        # Find all CSV files in the data folder
        csv_files = glob.glob(os.path.join(self.data_folder, '*.csv'))
        
        if not csv_files:
            print(f"⚠️  No CSV files found in '{self.data_folder}' folder")
            return {}
        
        print(f"\n📂 Found {len(csv_files)} CSV file(s)")
        print("="*70)
        
        # Load each CSV file
        for csv_file in csv_files:
            user_name = self._extract_user_name(csv_file)
            df = self._load_single_csv(csv_file)
            
            if df is not None:
                self.user_profiles[user_name] = df
                print(f"✅ Loaded: {user_name:<20} → {len(df)} transactions")
        
        print("="*70)
        print(f"✅ Total: {len(self.user_profiles)} users loaded\n")
        
        return self.user_profiles
    
    def _extract_user_name(self, filepath: str) -> str:
        """
        Extract user name from CSV filename
        
        Args:
            filepath: Full path to CSV file
            
        Returns:
            User name (filename without .csv)
        """
        filename = os.path.basename(filepath)
        user_name = filename.replace('.csv', '')
        return user_name
    
    def _load_single_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load a single CSV file
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            DataFrame with transaction data, or None if error
        """
        try:
            df = pd.read_csv(filepath)
            
            # Validate that required columns exist
            required_columns = ['first', 'cc_num', 'merchant', 'category', 'amt']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                print(f"⚠️  Warning: {filepath} missing columns: {missing_columns}")
                return None
            
            return df
            
        except Exception as e:
            print(f"❌ Error loading {filepath}: {e}")
            return None
    
    def get_user_by_cc_number(self, cc_num: str) -> pd.DataFrame:
        """
        Find a user's data by their credit card number
        
        Args:
            cc_num: Credit card number to search for
            
        Returns:
            DataFrame of user's transactions, or None if not found
        """
        for user_name, df in self.user_profiles.items():
            if str(df['cc_num'].iloc[0]) == str(cc_num):
                return df
        return None
    
    def get_user_statistics(self, cc_num: str) -> Dict:
        """
        Calculate statistics for a user based on their credit card number
        
        Args:
            cc_num: Credit card number
            
        Returns:
            Dictionary with user statistics
        """
        df = self.get_user_by_cc_number(cc_num)
        
        if df is None:
            return None
        
        stats = {
            'user_name': df['first'].iloc[0],
            'cc_num': cc_num,
            'total_transactions': len(df),
            'avg_amount': df['amt'].mean(),
            'std_amount': df['amt'].std(),
            'min_amount': df['amt'].min(),
            'max_amount': df['amt'].max(),
            'common_categories': df['category'].value_counts().to_dict(),
            'common_merchants': df['merchant'].value_counts().to_dict(),
            'common_cities': df['city'].value_counts().to_dict() if 'city' in df.columns else {}
        }
        
        return stats
    
    def print_user_profile(self, cc_num: str):
        """Print a user's profile in a nice format"""
        stats = self.get_user_statistics(cc_num)
        
        if stats is None:
            print(f"❌ No user found with credit card: {cc_num}")
            return
        
        print("\n" + "="*70)
        print(f"👤 USER PROFILE: {stats['user_name']}")
        print("="*70)
        print(f"💳 Credit Card: {stats['cc_num']}")
        print(f"📊 Total Transactions: {stats['total_transactions']}")
        print(f"💰 Average Amount: ${stats['avg_amount']:.2f}")
        print(f"📈 Min/Max: ${stats['min_amount']:.2f} / ${stats['max_amount']:.2f}")
        
        print(f"\n🏪 Top 5 Categories:")
        for category, count in list(stats['common_categories'].items())[:5]:
            percentage = (count / stats['total_transactions']) * 100
            print(f"   {category:<20} {count:>3} times ({percentage:>5.1f}%)")
        
        print(f"\n🛒 Top 5 Merchants:")
        for merchant, count in list(stats['common_merchants'].items())[:5]:
            percentage = (count / stats['total_transactions']) * 100
            print(f"   {merchant:<20} {count:>3} times ({percentage:>5.1f}%)")
        
        print("="*70 + "\n")


# Test this file independently
if __name__ == "__main__":
    print("Testing Data Loader...")
    
    loader = DataLoader(data_folder='../data')
    user_data = loader.load_all_csv_files()
    
    if user_data:
        # Show first user's profile
        first_user_df = list(user_data.values())[0]
        first_cc = first_user_df['cc_num'].iloc[0]
        loader.print_user_profile(first_cc)