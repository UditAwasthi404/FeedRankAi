import logging
from typing import Any, Dict, List, Type
import pandas as pd

logger = logging.getLogger("errors")


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
    dtypes: Dict[str, Any]
) -> bool:
    """
    Validates columns and type casting for intermediate data structures.
    Logs warnings or raises formatting deviations early.
    """
    # Verify presence of columns
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logger.error(f"Schema validation failure: Missing columns {missing_cols}")
        return False

    # Check typing compatibility
    for col, expected_type in dtypes.items():
        if col in df.columns:
            actual_dtype = df[col].dtype
            # Simple conversion verification
            try:
                # Force checking cast validation
                df[col].astype(expected_type)
            except (ValueError, TypeError) as e:
                logger.error(
                    f"Schema validation failure: Column '{col}' is type '{actual_dtype}', "
                    f"cannot cast to '{expected_type}' (Error: {e})"
                )
                return False
    return True


def validate_config(config: Dict[str, Any], required_keys: List[str]) -> bool:
    """
    Ensures target configuration profiles contain necessary parameters before executing steps.
    """
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        logger.error(f"Configuration validation failure: Missing required parameters {missing_keys}")
        return False
    return True
