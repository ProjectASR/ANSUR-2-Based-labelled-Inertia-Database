"""
generate_labels.py
==================
Reproduce the upper limb inertia labels from raw ANSUR II data.

Usage
-----
    python scripts/generate_labels.py \
        --input  path/to/ansur2_raw.csv \
        --output data/ansur2_inertia_dataset.csv

Raw ANSUR II data must be obtained separately from:
    https://www.openlab.psu.edu/ansur2/

Reference
---------
De Leva, P. (1996). Adjustments to Zatsiorsky-Seluyanov's segment
inertia parameters. Journal of Biomechanics, 29(9), 1223-1230.
"""

import argparse
import math
import numpy as np
import pandas as pd


# ── De Leva (1996) coefficients ───────────────────────────────────────────────
# Keys: segment name
# Values: dict with 'male' and 'female' → (c_m, c_d, c_rho)
#   c_m   = segment mass / body mass
#   c_d   = COM distance from proximal end / segment length
#   c_rho = radius of gyration about proximal axis / segment length

DELEVA = {
    "hand": {
        "male":   (0.00610, 0.7474, 0.6239),
        "female": (0.00590, 0.7900, 0.6003),
    },
    "forearm": {
        "male":   (0.01600, 0.4574, 0.5765),
        "female": (0.01380, 0.4559, 0.5360),
    },
    "upper_arm": {
        "male":   (0.02800, 0.5772, 0.5450),
        "female": (0.02550, 0.5754, 0.5720),
    },
}


def compute_inertia(body_mass, segment_length, segment, sex):
    """
    Compute moment of inertia about the proximal joint axis (kg·m²).

    Parameters
    ----------
    body_mass : float — total body mass (kg)
    segment_length : float — segment length (m)
    segment : str — 'hand', 'forearm', or 'upper_arm'
    sex : str — 'male' or 'female'

    Returns
    -------
    float — moment of inertia (kg·m²)
    """
    c_m, c_d, c_rho = DELEVA[segment][sex]
    m_s = c_m * body_mass                      # segment mass (kg)
    # Parallel axis theorem:
    #   I = m * (c_rho * L)^2  +  m * (c_d * L)^2
    #       radius of gyration term + COM offset term
    I = m_s * (c_rho * segment_length) ** 2 \
      + m_s * (c_d   * segment_length) ** 2
    return I


def derive_features(df_raw):
    """
    Map raw ANSUR II column names to model features and compute
    derived features.

    Parameters
    ----------
    df_raw : pd.DataFrame — raw ANSUR II data

    Returns
    -------
    pd.DataFrame — feature + label dataset
    """
    df = pd.DataFrame()

    # ── Gender ────────────────────────────────────────────────────────────────
    # ANSUR II uses 'SubjectNumericRace' and 'Gender' columns
    # Gender: 1 = male, 2 = female  →  recode to 1/0
    gender_col = [c for c in df_raw.columns
                  if 'gender' in c.lower() or 'sex' in c.lower()][0]
    df['gender_male'] = (df_raw[gender_col].astype(str)
                         .str.lower()
                         .map({'1': 1, '2': 0, 'male': 1, 'female': 0})
                         .fillna(0).astype(int))

    # ── Raw measurements (convert mm → m where necessary) ────────────────────
    def col(name):
        """Case-insensitive column lookup."""
        matches = [c for c in df_raw.columns if c.lower() == name.lower()]
        if not matches:
            raise KeyError(f"Column '{name}' not found. "
                           f"Available: {list(df_raw.columns)}")
        return df_raw[matches[0]]

    # ANSUR II stores lengths in mm; divide by 1000 to get metres
    df['age_years']          = col('age').astype(float)
    df['body_mass_kg']       = col('weightkg').astype(float)
    df['height_m']           = col('stature').astype(float) / 1000
    df['hand_length_m']      = col('handlength').astype(float) / 1000
    df['hand_breadth_m']     = col('handbreadthmetacarpal').astype(float) / 1000
    df['wrist_circ_m']       = col('wristcircumference').astype(float) / 1000
    df['forearm_length_m']   = (col('forearmhandlength').astype(float)
                                - col('handlength').astype(float)) / 1000
    df['forearm_circ_m']     = col('forearmcircumferenceflexed').astype(float) / 1000
    df['upper_arm_length_m'] = col('acromionradialelength').astype(float) / 1000
    df['upper_arm_circ_m']   = col('upperarmcircumferenceflexedtensed').astype(float) / 1000

    # ── Derived features ──────────────────────────────────────────────────────
    df['bmi'] = df['body_mass_kg'] / (df['height_m'] ** 2)

    # Volume proxies (cylinder approximation)
    df['hand_volume_m3']    = (df['hand_breadth_m']
                               * df['hand_length_m'] ** 2)
    df['forearm_volume_m3'] = ((df['forearm_circ_m'] ** 2)
                               * df['forearm_length_m'] / (4 * math.pi))
    df['uarm_volume_m3']    = ((df['upper_arm_circ_m'] ** 2)
                               * df['upper_arm_length_m'] / (4 * math.pi))

    # Normalised length ratios
    df['rel_hand_length']    = df['hand_length_m']      / df['height_m']
    df['rel_forearm_length'] = df['forearm_length_m']   / df['height_m']
    df['rel_uarm_length']    = df['upper_arm_length_m'] / df['height_m']

    # Wrist radius and hand aspect ratio
    df['wrist_radius_m']  = df['wrist_circ_m'] / (2 * math.pi)
    df['hand_aspect_ratio'] = df['hand_length_m'] / df['hand_breadth_m']

    # ── Inertia labels ────────────────────────────────────────────────────────
    sex_vec = np.where(df['gender_male'] == 1, 'male', 'female')

    df['I_hand_wrist'] = [
        compute_inertia(m, l, 'hand', s)
        for m, l, s in zip(df['body_mass_kg'],
                           df['hand_length_m'],
                           sex_vec)
    ]
    df['I_forearm_elbow'] = [
        compute_inertia(m, l, 'forearm', s)
        for m, l, s in zip(df['body_mass_kg'],
                           df['forearm_length_m'],
                           sex_vec)
    ]
    df['I_upperarm_shoulder'] = [
        compute_inertia(m, l, 'upper_arm', s)
        for m, l, s in zip(df['body_mass_kg'],
                           df['upper_arm_length_m'],
                           sex_vec)
    ]

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate upper limb inertia labels from raw ANSUR II data."
    )
    parser.add_argument('--input',  required=True,
                        help='Path to raw ANSUR II CSV file.')
    parser.add_argument('--output', default='data/ansur2_inertia_dataset.csv',
                        help='Output CSV path (default: data/ansur2_inertia_dataset.csv)')
    args = parser.parse_args()

    print(f"Reading raw ANSUR II data from: {args.input}")
    df_raw = pd.read_csv(args.input, low_memory=False)
    print(f"  Loaded {len(df_raw)} rows, {len(df_raw.columns)} columns.")

    print("Computing features and inertia labels...")
    df_out = derive_features(df_raw)

    print(f"Saving to: {args.output}")
    df_out.to_csv(args.output, index=False)

    print("\nDone.")
    print(f"  Subjects  : {len(df_out)}")
    print(f"  Male      : {df_out['gender_male'].sum()}")
    print(f"  Female    : {(df_out['gender_male'] == 0).sum()}")
    print(f"  Features  : {len(df_out.columns) - 3}")
    print(f"  Labels    : 3  (I_hand_wrist, I_forearm_elbow, I_upperarm_shoulder)")
    print(f"\nSample statistics:")
    print(df_out[['I_hand_wrist','I_forearm_elbow','I_upperarm_shoulder']].describe())


if __name__ == '__main__':
    main()
