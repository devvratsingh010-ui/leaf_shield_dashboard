import pandas as pd


def adc_to_moisture_pct(adc_val: int, dry_adc: int = 820, wet_adc: int = 310) -> float:
    """
    Converts capacitive soil moisture ADC (0-1023) to % volumetric moisture.
    Note: Capacitive sensors read HIGH ADC in dry air and LOW ADC in water.
    """
    if dry_adc == wet_adc:
        return 0.0
    pct = ((dry_adc - adc_val) / (dry_adc - wet_adc)) * 100.0
    return round(max(0.0, min(100.0, pct)), 2)


def adc_to_turbidity_ntu(adc_val: int, clear_adc: int = 850) -> float:
    """
    Converts optical turbidity sensor ADC (0-1023) to approximate NTU.
    Clear water yields high voltage/ADC; suspended soil sediment drops the ADC.
    """
    if adc_val >= clear_adc:
        return 0.0
    clear_v = (clear_adc / 1023.0) * 5.0
    curr_v = (adc_val / 1023.0) * 5.0
    drop_ratio = max(0.0, (clear_v - curr_v) / max(0.1, clear_v))
    ntu = (drop_ratio ** 1.35) * 3000.0
    return round(min(3000.0, ntu), 1)


def pulses_to_ml(pulses: int, pulses_per_liter: float = 450.0) -> float:
    """Converts water flow sensor pulses (e.g., YF-S201) to milliliters."""
    return round((pulses / pulses_per_liter) * 1000.0, 2)


def compute_rusle_c_factor(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes empirical RUSLE Cover-Management Factor (C) per coverage tier:
    C = Soil Loss (Covered) / Soil Loss (0% Bare Soil Baseline)
    """
    if df.empty or 0 not in df["cover_pct"].values:
        return pd.DataFrame()

    bare_mean = df[df["cover_pct"] == 0]["soil_loss_g"].mean()
    if bare_mean <= 0:
        return pd.DataFrame()

    summary = (
        df.groupby("cover_pct")
        .agg(
            mean_soil_loss_g=("soil_loss_g", "mean"),
            mean_runoff_ml=("runoff_ml", "mean"),
            mean_moisture_pct=("moisture_retained_pct", "mean"),
            trials_count=("soil_loss_g", "count"),
        )
        .reset_index()
        .sort_values("cover_pct")
    )

    summary["rusle_C_factor"] = (summary["mean_soil_loss_g"] / bare_mean).round(3)
    summary["erosion_reduction_pct"] = ((1.0 - summary["rusle_C_factor"]) * 100.0).round(1)
    return summary