"""
Tạo đặc trưng (feature engineering) cho dữ liệu giao dịch thẻ.

Quy tắc chống rò rỉ:
  * Nhóm A (theo dòng): chỉ dùng giá trị của chính dòng đó -> an toàn tuyệt đối.
  * Nhóm B, C (thống kê nhóm, tần suất): học trên TRAIN (không dùng nhãn), áp dụng cho valid/test.
  * Nhóm D (target encoding): có dùng nhãn -> trên train tính OUT-OF-FOLD (5 fold),
    còn valid/test dùng bảng mã học trên toàn bộ train. Có làm trơn (smoothing) để nhóm nhỏ không bị nhiễu.

Dùng:
    fe = FeatureBuilder().fit(train_raw)          # train_raw: DataFrame gốc có cột is_fraud
    X_train = fe.transform(train_raw, oof=True)   # target encoding out-of-fold
    X_valid = fe.transform(valid_raw)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TARGET = "is_fraud"
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
HIGH_RISK_CAT = ["Gift Cards", "Crypto Exchange", "Gaming"]

# Mô tả từng đặc trưng (dùng cho encoders.json và báo cáo)
FEATURE_DOC = {
    # ---- A. theo dòng
    "n_risk_flags": ("A", "Tổng 6 cờ boolean + [cvv_retry_count > 0]"),
    "n_network_flags": ("A", "used_vpn + ip_country_mismatch + is_foreign_transaction"),
    "n_identity_flags": ("A", "billing_shipping_mismatch + is_new_merchant + [cvv_retry_count > 0]"),
    "risk_x_velocity": ("A", "merchant_risk_score × velocity_score / 100"),
    "risk_plus_velocity": ("A", "merchant_risk_score + velocity_score"),
    "velocity_per_txn": ("A", "velocity_score / (txn_count_last_24h + 1)"),
    "txn_rate": ("A", "txn_count_last_24h / (hours_since_last_txn + 1)"),
    "amount_to_balance": ("A", "amount_usd / account_balance_usd"),
    "is_high_risk_category": ("A", "merchant_category ∈ {Gift Cards, Crypto Exchange, Gaming}"),
    "is_no_auth": ("A", "auth_method = No Authentication"),
    "weak_auth_risky_merchant": ("A", "is_no_auth × is_high_risk_category"),
    "cvv_x_no_auth": ("A", "cvv_retry_count × (1 + is_no_auth)"),
    "card_age_ratio": ("A", "card_age_months / (12 × customer_age)"),
    "is_senior": ("A", "customer_age ≥ 60"),
    # ---- B. thống kê nhóm (không dùng nhãn), học trên train
    "amount_vs_cat_median": ("B", "amount_usd / trung vị amount_usd của merchant_category (train)"),
    "risk_vs_cat_mean": ("B", "merchant_risk_score − trung bình merchant_risk_score của merchant_category (train)"),
    "velocity_vs_auth_mean": ("B", "velocity_score − trung bình velocity_score của auth_method (train)"),
    # ---- C. tần suất, học trên train
    "freq_merchant_category": ("C", "tần suất (tỉ lệ) của merchant_category trong train"),
    "freq_cat_x_auth": ("C", "tần suất của tổ hợp merchant_category × auth_method trong train"),
    # ---- D. target encoding (out-of-fold trên train)
    "te_merchant_category": ("D", "tỉ lệ gian lận đã làm trơn của merchant_category"),
    "te_auth_method": ("D", "tỉ lệ gian lận đã làm trơn của auth_method"),
    "te_cat_x_auth": ("D", "tỉ lệ gian lận đã làm trơn của merchant_category × auth_method"),
    "te_cat_x_channel": ("D", "tỉ lệ gian lận đã làm trơn của merchant_category × channel"),
    "te_auth_x_cvv": ("D", "tỉ lệ gian lận đã làm trơn của auth_method × cvv_retry_count"),
}

# Các đặc trưng đã thử nhưng loại (ghi lại trung thực trong báo cáo)
DROPPED_DOC = {
    "is_night": "giờ 0–5; AUC đơn biến 0,50, không có tín hiệu",
    "is_weekend": "day_of_week ∈ {5, 6}; AUC 0,504",
    "amount_is_round": "amount_usd là số nguyên; AUC 0,50",
    "log_amount": "log(amount_usd); cây cho kết quả y hệt amount_usd vì log đơn điệu",
    "hour_sin / hour_cos": "mã hoá chu kỳ giờ; giờ không có tín hiệu nên vô ích",
    "is_far_from_home": "distance_from_home_km > 30; AUC 0,50",
}

TE_PAIRS = {
    "te_merchant_category": ["merchant_category"],
    "te_auth_method": ["auth_method"],
    "te_cat_x_auth": ["merchant_category", "auth_method"],
    "te_cat_x_channel": ["merchant_category", "channel"],
    "te_auth_x_cvv": ["auth_method", "cvv_retry_count"],
}


def _key(df, cols):
    key = df[cols[0]].astype(str)
    for c in cols[1:]:
        key = key + "|" + df[c].astype(str)
    return key


def _te_table(key, y, prior, m):
    g = pd.DataFrame({"k": key.values, "y": y.values}).groupby("k")["y"].agg(["sum", "count"])
    return (g["sum"] + m * prior) / (g["count"] + m)


class FeatureBuilder:
    def __init__(self, smoothing=50, n_folds=5, seed=42):
        self.m, self.k, self.seed = smoothing, n_folds, seed

    def fit(self, train):
        y = train[TARGET]
        self.prior = float(y.mean())
        self.cat_amt_median = train.groupby("merchant_category")["amount_usd"].median()
        self.cat_risk_mean = train.groupby("merchant_category")["merchant_risk_score"].mean()
        self.auth_vel_mean = train.groupby("auth_method")["velocity_score"].mean()
        self.freq_cat = train["merchant_category"].value_counts(normalize=True)
        self.freq_cat_auth = _key(train, ["merchant_category", "auth_method"]).value_counts(normalize=True)
        self.te = {name: _te_table(_key(train, cols), y, self.prior, self.m) for name, cols in TE_PAIRS.items()}
        return self

    def _target_encode(self, df, oof):
        out = pd.DataFrame(index=df.index)
        if oof:  # chỉ dùng cho chính tập train đã fit
            skf = StratifiedKFold(self.k, shuffle=True, random_state=self.seed)
            keys = {name: _key(df, cols) for name, cols in TE_PAIRS.items()}
            res = {name: np.empty(len(df)) for name in TE_PAIRS}
            yv = df[TARGET]
            for fit_idx, enc_idx in skf.split(df, yv):
                prior = yv.iloc[fit_idx].mean()
                for name, key in keys.items():
                    table = _te_table(key.iloc[fit_idx], yv.iloc[fit_idx], prior, self.m)
                    res[name][enc_idx] = key.iloc[enc_idx].map(table).fillna(prior).values
            for name in TE_PAIRS:
                out[name] = res[name]
        else:
            for name, cols in TE_PAIRS.items():
                out[name] = _key(df, cols).map(self.te[name]).fillna(self.prior).values
        return out.astype("float32")

    def transform(self, df, oof=False):
        f = pd.DataFrame(index=df.index)
        b = df[BOOL].astype("int8")
        cvv_pos = (df["cvv_retry_count"] > 0).astype("int8")
        no_auth = (df["auth_method"] == "No Authentication").astype("int8")
        high_cat = df["merchant_category"].isin(HIGH_RISK_CAT).astype("int8")
        # A. theo dòng
        f["n_risk_flags"] = b.sum(axis=1) + cvv_pos
        f["n_network_flags"] = b[["used_vpn", "ip_country_mismatch", "is_foreign_transaction"]].sum(axis=1)
        f["n_identity_flags"] = b["billing_shipping_mismatch"] + b["is_new_merchant"] + cvv_pos
        f["risk_x_velocity"] = df["merchant_risk_score"] * df["velocity_score"] / 100
        f["risk_plus_velocity"] = df["merchant_risk_score"] + df["velocity_score"]
        f["velocity_per_txn"] = df["velocity_score"] / (df["txn_count_last_24h"] + 1)
        f["txn_rate"] = df["txn_count_last_24h"] / (df["hours_since_last_txn"] + 1)
        f["amount_to_balance"] = df["amount_usd"] / df["account_balance_usd"]
        f["is_high_risk_category"] = high_cat
        f["is_no_auth"] = no_auth
        f["weak_auth_risky_merchant"] = no_auth * high_cat
        f["cvv_x_no_auth"] = df["cvv_retry_count"] * (1 + no_auth)
        f["card_age_ratio"] = df["card_age_months"] / (12 * df["customer_age"])
        f["is_senior"] = (df["customer_age"] >= 60).astype("int8")
        # B. thống kê nhóm (học trên train)
        med = df["merchant_category"].map(self.cat_amt_median)
        f["amount_vs_cat_median"] = df["amount_usd"] / med
        f["risk_vs_cat_mean"] = df["merchant_risk_score"] - df["merchant_category"].map(self.cat_risk_mean)
        f["velocity_vs_auth_mean"] = df["velocity_score"] - df["auth_method"].map(self.auth_vel_mean)
        # C. tần suất (học trên train; nhóm chưa gặp -> 0)
        f["freq_merchant_category"] = df["merchant_category"].map(self.freq_cat).fillna(0)
        f["freq_cat_x_auth"] = _key(df, ["merchant_category", "auth_method"]).map(self.freq_cat_auth).fillna(0)
        # D. target encoding
        f = pd.concat([f, self._target_encode(df, oof)], axis=1)
        for c in f.columns:
            f[c] = f[c].astype("int8") if f[c].dtype.kind in "iub" else f[c].astype("float32")
        return f
