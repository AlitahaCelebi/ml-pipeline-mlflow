"""
Feature Engineering Module
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import List


class FeatureEngineer:
    """Feature engineering pipeline"""

    def __init__(self):
        self.scalers = {}
        self.encoders = {}

    def create_date_features(self, df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """
        Create features from date column

        Args:
            df: Input DataFrame
            date_col: Name of date column

        Returns:
            DataFrame with new date features
        """
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        df[f'{date_col}_year'] = df[date_col].dt.year
        df[f'{date_col}_month'] = df[date_col].dt.month
        df[f'{date_col}_day'] = df[date_col].dt.day
        df[f'{date_col}_dayofweek'] = df[date_col].dt.dayofweek
        df[f'{date_col}_quarter'] = df[date_col].dt.quarter
        df[f'{date_col}_is_weekend'] = df[date_col].dt.dayofweek.isin([5, 6]).astype(int)

        return df

    def create_aggregated_features(
        self,
        df: pd.DataFrame,
        group_col: str,
        agg_col: str,
        operations: List[str] = ['mean', 'sum', 'count']
    ) -> pd.DataFrame:
        """
        Create aggregated features

        Args:
            df: Input DataFrame
            group_col: Column to group by
            agg_col: Column to aggregate
            operations: List of aggregation operations

        Returns:
            DataFrame with aggregated features
        """
        agg_dict = {agg_col: operations}
        agg_features = df.groupby(group_col).agg(agg_dict).reset_index()

        # Flatten column names
        agg_features.columns = [
            f'{group_col}_{agg_col}_{op}' if op != '' else group_col
            for col, op in agg_features.columns
        ]

        return df.merge(agg_features, on=group_col, how='left')

    def scale_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        method: str = 'standard'
    ) -> pd.DataFrame:
        """
        Scale numeric features

        Args:
            df: Input DataFrame
            columns: Columns to scale
            method: Scaling method ('standard', 'minmax')

        Returns:
            DataFrame with scaled features
        """
        df = df.copy()

        if method == 'standard':
            scaler = StandardScaler()
        else:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()

        df[columns] = scaler.fit_transform(df[columns])
        self.scalers[method] = scaler

        return df

    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: List[str],
        method: str = 'label'
    ) -> pd.DataFrame:
        """
        Encode categorical features

        Args:
            df: Input DataFrame
            columns: Columns to encode
            method: Encoding method ('label', 'onehot')

        Returns:
            DataFrame with encoded features
        """
        df = df.copy()

        if method == 'label':
            for col in columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le

        elif method == 'onehot':
            df = pd.get_dummies(df, columns=columns, drop_first=True)

        return df
