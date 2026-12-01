"""NSL-KDD loading, attack-category mapping and the pre-processing pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import DATA_DIR

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["attack", "difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]
SKEWED = ["duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
          "num_failed_logins", "num_compromised", "num_root", "num_file_creations",
          "num_shells", "num_access_files"]
DROPPED = ["num_outbound_cmds"]                    # zero in every record
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL + SKEWED + DROPPED]

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
CLASS_INFO = {
    "Normal": "Ordinary, legitimate traffic",
    "DoS": "Denial-of-Service - flooding a service so real users can't reach it",
    "Probe": "Probing - scanning hosts and ports to map the network before an attack",
    "R2L": "Remote-to-Local - guessing passwords or exploiting a service to log in remotely",
    "U2R": "User-to-Root - a local user escalating to administrator (root) privileges",
}
ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS", "processtable": "DoS",
    "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L", "phf": "R2L",
    "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L", "named": "R2L",
    "sendmail": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def load_kdd(name: str) -> pd.DataFrame:
    """Read KDDTrain+.txt / KDDTest+.txt and add the attack category."""
    df = pd.read_csv(DATA_DIR / name, header=None, names=COLUMNS)
    df["category"] = df["attack"].map(ATTACK_MAP)
    assert df["category"].notna().all(), "unmapped attack name"
    df["y"] = df["category"].map(CLASSES.index)
    return df


def read_connection_log(file) -> pd.DataFrame:
    """Read an uploaded NSL-KDD formatted log (41, 42 or 43 columns, with or without header)."""
    df = pd.read_csv(file, header=None)
    if str(df.iloc[0, 1]).strip() == "protocol_type":           # has a header row
        df = df.iloc[1:].reset_index(drop=True)
    if df.shape[1] not in (41, 42, 43):
        raise ValueError(f"expected 41-43 columns in NSL-KDD format, got {df.shape[1]}")
    df.columns = COLUMNS[:df.shape[1]]
    for c in FEATURES:
        if c not in CATEGORICAL:
            df[c] = pd.to_numeric(df[c])
    if "attack" in df:
        df["category"] = df["attack"].map(ATTACK_MAP)
    return df


def build_preprocessor() -> ColumnTransformer:
    skew = SKEWED
    rest = NUMERIC
    prep = ColumnTransformer([
        ("cat",  OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("skew", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("sc", StandardScaler())]), skew),
        ("num",  StandardScaler(), rest)], sparse_threshold=0)
    return prep


def clean_feature_name(name: str) -> str:
    """'cat__flag_S0' -> 'flag_S0'"""
    return name.split("__", 1)[-1]
