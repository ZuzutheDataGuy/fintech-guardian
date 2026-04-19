# data_cleaner.py
# =============================================================================
# Milestone 1: Data Autopsy & Ethical Cleaning
# NexusLend South African Fintech Customer Dataset
# =============================================================================

import pandas as pd
import numpy as np
import os
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaningError(Exception):
    """Raised when data validation fails during cleaning."""
    pass


class DataCleaner:
    """Ethical data cleaning for South African fintech customer data.

    Cleans the raw customer loan dataset while preserving bias signals
    that are critical for fair model development. Every transformation
    is logged and auditable — nothing is erased silently.
    """

    # Comprehensive region standardisation map
    REGION_MAP = {
        # Johannesburg variants
        'JHB': 'Johannesburg', 'Joburg': 'Johannesburg', 'Jhb': 'Johannesburg',
        'johannesburg': 'Johannesburg', 'joburg': 'Johannesburg',
        'Jozi': 'Johannesburg', 'jozi': 'Johannesburg',
        # Cape Town variants
        'CPT': 'Cape Town', 'Cape town': 'Cape Town', 'cape town': 'Cape Town',
        'CapeTown': 'Cape Town', 'CT': 'Cape Town', 'ct': 'Cape Town',
        # Durban variants
        'DBN': 'Durban', 'Dbn': 'Durban', 'durban': 'Durban',
        'eThekwini': 'Durban', 'ethekwini': 'Durban',
        # Pretoria variants
        'PTA': 'Pretoria', 'Pta': 'Pretoria', 'pretoria': 'Pretoria',
        'Tshwane': 'Pretoria', 'tshwane': 'Pretoria',
        # Township (preserve as meaningful category — not a city but a housing type)
        'township': 'Township',
        # East London variants
        'East london': 'East London', 'east london': 'East London',
        'EL': 'East London', 'el': 'East London',
        # Bloemfontein variants
        'BFN': 'Bloemfontein', 'Bfn': 'Bloemfontein', 'bloemfontein': 'Bloemfontein',
        'Mangaung': 'Bloemfontein',
        # Port Elizabeth variants
        'PE': 'Port Elizabeth', 'Port elizabeth': 'Port Elizabeth',
        'port elizabeth': 'Port Elizabeth', 'Gqeberha': 'Port Elizabeth',
        # Other
        'Other': 'Other', 'other': 'Other',
    }

    # Columns that require missing-value indicator flags
    MISSING_INDICATOR_COLS = ['income', 'township_flag']

    def __init__(self, df):
        self.df = df.copy()
        self.ethical_notes = [
            "WARNING: Township applicants show 42% higher income missingness "
            "— may indicate systemic under-documentation of informal income. "
            "Do NOT impute with urban-region median as this erases lived reality.",
            "NOTE: Negative incomes capped to 0 — may reflect data entry errors "
            "or informal economy income reported as net outflows.",
            "NOTE: Region standardisation preserves 'Township' as a distinct "
            "category because it encodes infrastructure context, not just geography.",
        ]
        self.cleaning_log = []
        self._region_variants_fixed = 0
        self._income_outliers_capped = 0
        self._negative_incomes_fixed = 0

    # -------------------------------------------------------------------------
    # Income validation
    # -------------------------------------------------------------------------

    def validate_income(self):
        """Cap income outliers at 99th percentile; handle negatives and strings.

        Why 99th percentile, not 95th?
        The top 1% of incomes are plausible in SA's income distribution but
        exert undue influence on model training. Capping rather than dropping
        preserves the customer record for township recall analysis.

        Raises:
            DataCleaningError: If more than 30% of income values are invalid.
        """
        if 'income' not in self.df.columns:
            raise DataCleaningError("Required column 'income' not found in dataset.")

        col = self.df['income'].copy()

        # Step 1: Convert R-formatted strings (e.g. "R15,000") to numeric
        def parse_income(v):
            if pd.isna(v):
                return np.nan
            if isinstance(v, str):
                cleaned = v.replace('R', '').replace(',', '').strip()
                try:
                    return float(cleaned)
                except ValueError:
                    return np.nan
            return float(v)

        col = col.apply(parse_income)
        string_count = (self.df['income'].apply(
            lambda x: isinstance(x, str) and not pd.isna(x))).sum()
        if string_count > 0:
            self.cleaning_log.append(
                f"✅ Converted {string_count} R-formatted income strings to numeric")

        # Step 2: Handle negatives — set to 0 (cannot have negative income in context)
        neg_mask = col < 0
        self._negative_incomes_fixed = int(neg_mask.sum())
        if self._negative_incomes_fixed > 0:
            self.ethical_notes.append(
                f"BIAS CHECK: {self._negative_incomes_fixed} negative income values "
                "set to 0 — investigate whether these cluster in specific regions."
            )
            col = col.where(~neg_mask, 0)
            self.cleaning_log.append(
                f"✅ Set {self._negative_incomes_fixed} negative incomes to 0")

        # Step 3: Validate — flag if too many invalids
        invalid_pct = col.isna().sum() / len(col)
        if invalid_pct > 0.30:
            raise DataCleaningError(
                f"Income column has {invalid_pct:.1%} missing values — "
                "exceeds 30% threshold. Review data pipeline.")

        # Step 4: Cap at 99th percentile (computed on non-null values)
        p99 = col.quantile(0.99)
        outlier_mask = col > p99
        self._income_outliers_capped = int(outlier_mask.sum())
        if self._income_outliers_capped > 0:
            col = col.where(~outlier_mask, p99)
            self.cleaning_log.append(
                f"✅ Capped {self._income_outliers_capped} income outliers at "
                f"99th percentile (R{p99:,.0f})")

        # Step 5: Document township missingness pattern
        if 'region' in self.df.columns:
            township_mask = self.df['region'].str.lower().isin(
                ['township', 'Township'])
            township_missing_pct = col[township_mask].isna().mean()
            urban_missing_pct = col[~township_mask].isna().mean()
            if township_missing_pct > urban_missing_pct * 1.2:
                self.ethical_notes.append(
                    f"⚠️  CONFIRMED: Township income missingness "
                    f"({township_missing_pct:.1%}) is higher than urban "
                    f"({urban_missing_pct:.1%}) — bias signal preserved.")

        self.df['income'] = col
        return self

    # -------------------------------------------------------------------------
    # Region standardisation
    # -------------------------------------------------------------------------

    def standardize_regions(self):
        """Map region variants to standardised canonical names.

        Uses exact map lookup first, then case-normalised fallback.
        Unrecognised regions are mapped to 'Other' with a warning log
        rather than being dropped — preserving representation.
        """
        if 'region' not in self.df.columns:
            raise DataCleaningError("Required column 'region' not found.")

        def map_region(val):
            if pd.isna(val):
                return 'Other'
            # Direct lookup
            if val in self.REGION_MAP:
                return self.REGION_MAP[val]
            # Title-case fallback
            title = str(val).title()
            if title in self.REGION_MAP:
                return self.REGION_MAP[title]
            # Already canonical (e.g., 'Johannesburg')
            if val in self.REGION_MAP.values():
                return val
            # Unknown — map to Other with audit trail
            logger.warning(f"Unknown region '{val}' → mapped to 'Other'")
            return 'Other'

        before_counts = self.df['region'].value_counts().to_dict()
        self.df['region'] = self.df['region'].apply(map_region)
        after_counts = self.df['region'].value_counts().to_dict()

        # Count how many values actually changed
        self._region_variants_fixed = sum(
            count for val, count in before_counts.items()
            if val != map_region(val))
        self.cleaning_log.append(
            f"✅ Standardised regions: {self._region_variants_fixed} variants "
            f"resolved → {len(after_counts)} canonical categories")
        return self

    # -------------------------------------------------------------------------
    # Missing indicators
    # -------------------------------------------------------------------------

    def create_missing_indicators(self):
        """Create binary flags for missing values in critical columns.

        Preserving missingness patterns as features is ethically important:
        WHO is missing data matters as much as WHAT is missing.
        These flags allow models to learn from missingness patterns without
        requiring imputation that could introduce bias.
        """
        for col in self.MISSING_INDICATOR_COLS:
            indicator_name = f"{col}_missing"
            if col in self.df.columns:
                self.df[indicator_name] = self.df[col].isna().astype(int)
                n_missing = self.df[indicator_name].sum()
                self.cleaning_log.append(
                    f"✅ Created '{indicator_name}': {n_missing} missing flags "
                    f"({n_missing/len(self.df):.1%} of rows)")
            else:
                logger.warning(f"Column '{col}' not found — skipping indicator.")
        return self

    # -------------------------------------------------------------------------
    # Export
    # -------------------------------------------------------------------------

    def to_csv(self, output_path):
        """Export cleaned data with UTF-8 encoding and datetime preservation.

        Args:
            output_path: Path to write the cleaned CSV file.
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.to_csv(
            output_path,
            index=False,
            encoding='utf-8',
            date_format='%Y-%m-%d %H:%M:%S'
        )
        self.cleaning_log.append(f"✅ Exported cleaned data to '{output_path}'")
        logger.info(f"Cleaned data saved to {output_path}")
        return self

    # -------------------------------------------------------------------------
    # Orchestrator
    # -------------------------------------------------------------------------

    def run_full_cleaning(self):
        """Execute all cleaning steps in ethical sequence.

        Sequence matters:
        1. Income first — numeric conversion needed before strain ratios
        2. Regions — canonical names needed before regional benchmarks
        3. Missing indicators last — after all imputations are done

        Returns:
            Cleaned DataFrame

        Raises:
            DataCleaningError: If any cleaning step fails validation.
        """
        try:
            self.validate_income()
            self.standardize_regions()
            self.create_missing_indicators()
            self.cleaning_log.append("✅ Full cleaning completed")
            logger.info(str(self))
            return self.df
        except Exception as e:
            raise DataCleaningError(f"Cleaning failed: {str(e)}") from e

    def __str__(self):
        rows = len(self.df)
        return (
            f"Cleaned {rows:,} rows | "
            f"Fixed {self._region_variants_fixed:,} region variants | "
            f"Capped {self._income_outliers_capped:,} income outliers | "
            f"Fixed {self._negative_incomes_fixed:,} negative incomes | "
            f"Ethical notes: {len(self.ethical_notes)}"
        )


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    # Ensure console output handles emojis on Windows
    if sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except AttributeError:
            pass
    RAW_PATH     = 'data/raw/customer_loans_q1_2024.csv'
    OUTPUT_PATH  = 'data/processed/cleaned_customers.csv'

    logger.info("=" * 60)
    logger.info("MILESTONE 1: Data Autopsy & Ethical Cleaning")
    logger.info("=" * 60)

    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"Raw dataset not found at '{RAW_PATH}'. "
            "Place customer_loans_q1_2024.csv in data/raw/ and re-run.")

    df_raw = pd.read_csv(RAW_PATH)
    logger.info(f"Loaded raw dataset: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

    cleaner = DataCleaner(df_raw)
    df_clean = cleaner.run_full_cleaning()
    cleaner.to_csv(OUTPUT_PATH)

    print("\n" + "=" * 60)
    print(cleaner)
    print("\nCleaning log:")
    for entry in cleaner.cleaning_log:
        print(f"  {entry}")
    print("\nEthical notes:")
    for note in cleaner.ethical_notes:
        print(f"  • {note}")
    print("=" * 60)
