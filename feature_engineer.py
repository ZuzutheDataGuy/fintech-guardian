# feature_engineer.py
# =============================================================================
# Milestone 2: Context-Aware Feature Engineering
# NexusLend South African Fintech Dataset
# =============================================================================

import pandas as pd
import numpy as np
import os
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Create business-intelligent features with ethical safeguards.

    Every feature created here has an explicit business rationale documented
    in feature_metadata. Features are validated for multicollinearity before
    export to prevent the model from amplifying correlated signals.
    """

    # Correlation threshold above which features are flagged/dropped
    MULTICOLLINEARITY_THRESHOLD = 0.85

    def __init__(self, df):
        self.df = df.copy()
        self.feature_metadata = {}
        self._new_features = []
        self._dropped_features = []

        # Pre-populate metadata for base features that feed into engineered ones
        self.feature_metadata['income'] = (
            "Monthly income (ZAR). Core affordability signal. "
            "High missingness in township regions — preserve missing indicator.")
        self.feature_metadata['debt'] = (
            "Total outstanding debt (ZAR). Key driver of financial strain.")
        self.feature_metadata['load_shedding_hours'] = (
            "Daily hours without electricity. Proxy for transaction failure risk "
            "and customer frustration with digital banking services.")
        self.feature_metadata['support_tickets'] = (
            "Count of support interactions. Zero-inflated distribution — "
            "zero may mean no problems OR no engagement.")

    # -------------------------------------------------------------------------
    # Financial strain ratio
    # -------------------------------------------------------------------------

    def create_financial_strain_ratio(self):
        """Calculate debt-to-income ratio with safe zero handling.

        Business rationale:
            Absolute debt amounts don't predict churn — debt RELATIVE to income
            does. A R50k debt is manageable at R80k/month income but catastrophic
            at R8k/month. This ratio captures that proportional burden.

        Zero handling:
            Uses np.where() to avoid division-by-zero. Zero income → ratio capped
            at 10.0 (very high strain) rather than inf/NaN which would break models.
        """
        income = pd.to_numeric(self.df['income'], errors='coerce')
        debt   = pd.to_numeric(self.df['debt'], errors='coerce').fillna(0)

        self.df['debt_to_income'] = np.where(
            income > 0,
            np.minimum(debt / income, 10.0),   # cap at 10× — beyond this, all equal risk
            10.0                                # zero income = maximum strain
        )
        self._new_features.append('debt_to_income')
        self.feature_metadata['debt_to_income'] = (
            "Debt-to-income ratio (capped at 10.0). "
            "Critical churn predictor: customers above 0.6 require human review "
            "per ethical guidelines. Zero income mapped to 10.0 (maximum strain).")
        logger.info("✅ Created 'debt_to_income'")
        return self

    # -------------------------------------------------------------------------
    # Cyclical load-shedding encoding
    # -------------------------------------------------------------------------

    def encode_load_shedding_impact(self):
        """Convert load-shedding hours to cyclical sin/cos features.

        Business rationale:
            Load shedding follows a weekly schedule (Stages 1-6) creating a
            cyclical pattern. A linear encoding treats Stage 6 (max=16h) as
            maximally different from Stage 0, but Friday-evening Stage 4 may
            cluster more with Monday-morning Stage 4 than with a mid-week Stage 6.
            Sin/cos encoding preserves this circular relationship.

        Transformation:
            Normalise hours to [0, 2π] range, then apply sin and cos.
            Max hours set to 16 (Stage 6 practical maximum).
        """
        hours = pd.to_numeric(self.df['load_shedding_hours'], errors='coerce').fillna(0)
        max_hours = 16.0
        angle = (hours / max_hours) * 2 * np.pi

        self.df['load_shedding_sin'] = np.sin(angle)
        self.df['load_shedding_cos'] = np.cos(angle)
        self._new_features.extend(['load_shedding_sin', 'load_shedding_cos'])

        self.feature_metadata['load_shedding_sin'] = (
            "Sine component of cyclical load-shedding encoding. "
            "Preserves circular relationship: 16h close to 0h in cycle.")
        self.feature_metadata['load_shedding_cos'] = (
            "Cosine component of cyclical load-shedding encoding. "
            "Pair with load_shedding_sin for complete directional signal.")
        logger.info("✅ Created load shedding cyclical encoding (sin/cos)")
        return self

    # -------------------------------------------------------------------------
    # Regional benchmarks — leakage-safe
    # -------------------------------------------------------------------------

    def regional_benchmarks(self, train_stats=None):
        """Add region-level aggregates without data leakage.

        Business rationale:
            A customer earning R15k in Johannesburg is in a different economic
            position than one earning R15k in a township. Regional benchmarks
            contextualise individual financial behaviour relative to local norms.

        Leakage prevention:
            In training mode (train_stats=None): compute stats from training
            data only and return them for reuse at inference time.
            In inference mode: merge pre-computed training stats — NEVER
            recalculate from test data.

        Args:
            train_stats: Pre-computed regional statistics dict (inference mode).
                         If None, computes from current dataframe (training mode).

        Returns:
            self (and sets self.train_region_stats for later reuse)
        """
        if train_stats is None:
            # Training mode — compute from available data
            income_num = pd.to_numeric(self.df['income'], errors='coerce')
            stats = self.df.groupby('region').agg(
                region_median_income=('income', lambda x:
                    pd.to_numeric(x, errors='coerce').median()),
                region_mean_debt=('debt', 'mean'),
                region_churn_rate=('churn', 'mean') if 'churn' in self.df.columns
                    else ('debt', lambda x: np.nan),
                region_count=('income', 'count')
            ).reset_index()

            # Warn on small region samples — estimates will be noisy
            small_regions = stats[stats['region_count'] < 50]['region'].tolist()
            if small_regions:
                self.feature_metadata['_regional_benchmark_warning'] = (
                    f"⚠️  Small sample warning: regions {small_regions} have <50 "
                    "samples. Regional benchmarks may be unreliable for these groups.")
                logger.warning(f"Small region samples: {small_regions}")

            self.train_region_stats = stats
        else:
            stats = pd.DataFrame(train_stats)

        # Merge regional stats onto main dataframe
        self.df = self.df.merge(
            stats[['region', 'region_median_income', 'region_mean_debt']],
            on='region', how='left')

        # Income relative to regional median (individual context)
        income_num = pd.to_numeric(self.df['income'], errors='coerce')
        self.df['income_vs_region'] = np.where(
            self.df['region_median_income'] > 0,
            income_num / self.df['region_median_income'],
            1.0)

        self._new_features.extend(
            ['region_median_income', 'region_mean_debt', 'income_vs_region'])
        self.feature_metadata['region_median_income'] = (
            "Median income for customer's region (leakage-safe, training stats). "
            "Contextualises individual income relative to local norms.")
        self.feature_metadata['income_vs_region'] = (
            "Individual income / regional median income. "
            "Ratio < 1 = below-average earner for region — higher churn risk.")
        logger.info("✅ Created regional benchmark features")
        return self

    # -------------------------------------------------------------------------
    # Zero-inflated support tickets
    # -------------------------------------------------------------------------

    def handle_zero_inflated_support_tickets(self):
        """Two-part transformation for zero-inflated support_tickets.

        Business rationale:
            Support ticket counts are zero-inflated (majority = 0). A standard
            log transform fails at zero. We split the signal into two parts:
            1. Binary: did this customer contact support AT ALL?
            2. Log-count: among those who did, how many times?
            This two-part model captures both engagement and escalation.
        """
        tickets = pd.to_numeric(
            self.df['support_tickets'], errors='coerce').fillna(0)

        # Part 1: Binary engagement flag
        self.df['had_support_contact'] = (tickets > 0).astype(int)

        # Part 2: Log(count + 1) — safe for zeros, compresses heavy tail
        self.df['support_tickets_log'] = np.log1p(tickets)

        self._new_features.extend(['had_support_contact', 'support_tickets_log'])
        self.feature_metadata['had_support_contact'] = (
            "Binary: did customer contact support at all? (1=yes, 0=no). "
            "Part 1 of two-part zero-inflated model for support_tickets.")
        self.feature_metadata['support_tickets_log'] = (
            "Log(support_tickets + 1). Compresses heavy tail of repeat callers. "
            "Part 2 of two-part model — captures escalation severity.")
        logger.info("✅ Created zero-inflated support ticket features")
        return self

    # -------------------------------------------------------------------------
    # Multicollinearity check
    # -------------------------------------------------------------------------

    def check_multicollinearity(self):
        """Flag and optionally drop features with |correlation| > threshold.

        Uses pairwise Pearson correlation on numeric features only.
        When two features are highly correlated, the one listed later in
        self._new_features is dropped (keeps the more interpretable one).
        """
        numeric_features = [
            f for f in self._new_features
            if f in self.df.columns
            and pd.api.types.is_numeric_dtype(self.df[f])
        ]

        if len(numeric_features) < 2:
            return self

        corr_matrix = self.df[numeric_features].corr().abs()
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        high_corr_pairs = [
            (col, row, upper_tri.loc[row, col])
            for col in upper_tri.columns
            for row in upper_tri.index
            if not pd.isna(upper_tri.loc[row, col])
            and upper_tri.loc[row, col] > self.MULTICOLLINEARITY_THRESHOLD
        ]

        for feat_a, feat_b, corr_val in high_corr_pairs:
            logger.warning(
                f"⚠️  Multicollinearity: '{feat_a}' ↔ '{feat_b}' "
                f"(r={corr_val:.3f} > {self.MULTICOLLINEARITY_THRESHOLD})")
            # Drop the second feature in the pair
            if feat_b in self.df.columns and feat_b not in self._dropped_features:
                self.df.drop(columns=[feat_b], inplace=True)
                self._dropped_features.append(feat_b)
                logger.info(f"  Dropped '{feat_b}' to reduce multicollinearity")

        return self

    # -------------------------------------------------------------------------
    # Orchestrator
    # -------------------------------------------------------------------------

    def run_full_engineering(self):
        """Execute all feature engineering steps in correct order.

        Order matters:
        1. Financial strain ratio (requires income + debt)
        2. Load shedding encoding (standalone)
        3. Zero-inflated tickets (standalone)
        4. Regional benchmarks (requires region column + churn for stats)
        5. Multicollinearity check (runs last on all new features)

        Returns:
            Engineered DataFrame

        Raises:
            ValueError: If any engineering step fails.
        """
        try:
            self.create_financial_strain_ratio()
            self.encode_load_shedding_impact()
            self.handle_zero_inflated_support_tickets()
            self.regional_benchmarks()
            self.check_multicollinearity()
            logger.info(str(self))
            return self.df
        except Exception as e:
            raise ValueError(f"Feature engineering failed: {str(e)}") from e

    def __str__(self):
        n_new = len(self._new_features)
        n_drop = len(self._dropped_features)
        # Approximate max VIF using max correlation as proxy
        numeric_cols = [f for f in self._new_features
                        if f in self.df.columns
                        and pd.api.types.is_numeric_dtype(self.df[f])]
        if len(numeric_cols) >= 2:
            max_corr = self.df[numeric_cols].corr().abs().where(
                np.triu(np.ones((len(numeric_cols),)*2), k=1).astype(bool)
            ).max().max()
            vif_approx = round(1 / max(1 - max_corr**2, 0.01), 1) if not np.isnan(max_corr) else 'N/A'
        else:
            vif_approx = 'N/A'
        return (
            f"Created {n_new} new features | "
            f"Dropped {n_drop} for multicollinearity | "
            f"Max VIF (approx): {vif_approx}"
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
    INPUT_PATH  = 'data/processed/cleaned_customers.csv'
    OUTPUT_PATH = 'data/processed/engineered_features.csv'

    logger.info("=" * 60)
    logger.info("MILESTONE 2: Context-Aware Feature Engineering")
    logger.info("=" * 60)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Cleaned data not found at '{INPUT_PATH}'. "
            "Run data_cleaner.py first.")

    df = pd.read_csv(INPUT_PATH)
    logger.info(f"Loaded cleaned dataset: {df.shape}")

    engineer = FeatureEngineer(df)
    df_engineered = engineer.run_full_engineering()

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df_engineered.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')

    print("\n" + "=" * 60)
    print(engineer)
    print("\nNew features created:")
    for feat in engineer._new_features:
        if feat in df_engineered.columns:
            rationale = engineer.feature_metadata.get(feat, 'No metadata')
            print(f"  • {feat}: {rationale[:80]}...")
    print("\nDropped features:", engineer._dropped_features or "None")
    print(f"\nFinal dataset: {df_engineered.shape[0]:,} rows × "
          f"{df_engineered.shape[1]} columns")
    print(f"Saved to: {OUTPUT_PATH}")
    print("=" * 60)
