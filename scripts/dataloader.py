"""Cardio-oncology 12-lead ECG dataset and patient-level data module."""

import ast
import os
import re
import time
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from utils.paths import (
    DEIDPATH,
    ECG_NPY_SUBDIR,
    FOLLOW_UP_CSV,
    HEADPATH,
    LABELS_DEFAULT_CSV,
    LABELS_FIRST_CANCER_CSV,
    LABELS_MORTALITY_CSV,
    LABELS_SURROGATE_CSV,
    METADATA_DEFAULT_CSV,
    METADATA_SURROGATE_CSV,
    NO_DATE_PAT_CSV,
    PRECOMPUTED_LABELS_SUBDIR,
    PRECOMPUTED_SPLITS_SUBDIR,
    TABULAR_FULL_CSV,
    TRASTUZUMAB_PTS_CSV,
)
from utils.preprocessing import (
    butter_band,
    butter_highpass,
    butter_lowpass,
    ecg_fm_second_segment_preprocessing,
    ecg_fm_simpler,
    extract_median_beat,
    just_mVs,
    neurokit_filter,
    normalize,
    normalize_v2,
    normalize_v3,
    notch,
    scale,
    upsample_ecg,
    zero_mode,
)


def dict_collate_fn(batch):
    return {key: torch.stack([d[key] for d in batch]) for key in batch[0]}


def create_data_loader(dataset, batch_size=64, shuffle=True, num_workers=0, drop_last=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=dict_collate_fn,
        drop_last=drop_last,
    )


def parse_subset(x):
    if isinstance(x, str):
        try:
            parsed = ast.literal_eval(x)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []
    return x if isinstance(x, list) else []


class CardioOncDataset(Dataset):
    """Multi-disease longitudinal 12-lead ECG + clinical tabular + treatment dataset."""

    _extra_key_columns = []
    _extra_path_columns = []

    def __init__(
        self,
        twelve_lead=True,
        labels=None,
        event_labels=None,
        years=None,
        ecg_12_transforms=None,
        tabular_columns_to_use=None,
        age_group="all",
        ecg_subset="all",
        since="CANCER",
        cancers=None,
        sample_propn=1.0,
        use_saved=False,
        time_tabular_features=False,
        cumulative=False,
        historical_features_in_baseline=False,
        anth_holdout=False,
        include_cvd_drugs=True,
        likelihood_loss=False,
        counterfactual_model=True,
        relabeled_step=False,
        path_to_relabeled="",
        drop_peds=True,
        surrogate_test=False,
        predict_cancer=False,
        mortality=False,
        mask_cvd=False,
        diseases_to_mask=None,
        random_seed=42,
    ):
        labels = list(labels) if labels is not None else []
        event_labels = list(event_labels) if event_labels is not None else []
        years = list(years) if years is not None else []
        ecg_12_transforms = list(ecg_12_transforms) if ecg_12_transforms is not None else []
        tabular_columns_to_use = list(tabular_columns_to_use) if tabular_columns_to_use is not None else []
        cancers = list(cancers) if cancers is not None else []
        diseases_to_mask = list(diseases_to_mask) if diseases_to_mask is not None else []

        self.since = since
        self.random_seed = random_seed
        self.num_diseases = len(labels)
        self.date = datetime.today().strftime("%Y-%m-%d")
        self.use_saved = use_saved
        self.time_tabular_features = time_tabular_features
        self.historical_features_in_baseline = historical_features_in_baseline
        self.anth_holdout = anth_holdout
        self.cumulative = cumulative
        self.likelihood_loss = likelihood_loss
        self.counterfactual_model = counterfactual_model
        self.relabeled_step = relabeled_step
        self.path_to_relabeled = path_to_relabeled
        self.mask_cvd = mask_cvd
        self.diseases_to_mask = diseases_to_mask
        self.age_group = age_group
        self.ecg_subset = ecg_subset
        self.cancers = cancers
        self.sample_propn = sample_propn
        self.twelve_lead = twelve_lead
        self.labels = labels
        self.event_labels = event_labels
        self.years = years
        self.uses_tabular_data = False

        meta_csv = METADATA_SURROGATE_CSV if surrogate_test else METADATA_DEFAULT_CSV
        self.META_DATA = pd.read_csv(os.path.join(DEIDPATH, meta_csv))
        self._preprocess_metadata_hook()

        if self.sample_propn != 1.0:
            self.META_DATA = self.META_DATA.sample(frac=self.sample_propn, random_state=self.random_seed)

        if age_group == "childhood":
            self.META_DATA = self.META_DATA[self.META_DATA["AGE_AT_DIAGNOSIS"] < 20]
        elif age_group == "AYA":
            self.META_DATA = self.META_DATA[(self.META_DATA["AGE_AT_DIAGNOSIS"] > 14) & (self.META_DATA["AGE_AT_DIAGNOSIS"] < 40)]
        elif age_group == "under_40":
            self.META_DATA = self.META_DATA[self.META_DATA["AGE_AT_DIAGNOSIS"] < 40]
        elif age_group == "under_30":
            self.META_DATA = self.META_DATA[self.META_DATA["AGE_AT_DIAGNOSIS"] < 30]
        elif age_group == "under_50":
            self.META_DATA = self.META_DATA[self.META_DATA["AGE_AT_DIAGNOSIS"] < 50]

        # Adult cohort filter (AGE_AT_ECG >= 18) and drop patients missing diagnosis date
        ages = pd.read_csv(os.path.join(DEIDPATH, TABULAR_FULL_CSV), usecols=["ECG_PATH", "AGE_AT_ECG"])
        over_18 = ages.loc[ages["AGE_AT_ECG"] >= 18, "ECG_PATH"]
        no_date_path = os.path.join(DEIDPATH, NO_DATE_PAT_CSV)
        if os.path.exists(no_date_path):
            to_drop = pd.read_csv(no_date_path)["PAT_UUID"]
            self.META_DATA = self.META_DATA[~self.META_DATA["PAT_ID"].isin(to_drop)]
        self.META_DATA = self.META_DATA[self.META_DATA["ECG_PATH"].isin(over_18)]

        if ecg_subset != "all":
            self.META_DATA["ECG_SUBSET"] = self.META_DATA["ECG_SUBSET"].apply(parse_subset)
            if ecg_subset == "pre_first_treatment":
                self.META_DATA = self.META_DATA[
                    ~self.META_DATA["ECG_SUBSET"].apply(lambda x: "post_first_treatment" in x if isinstance(x, list) else False)
                ]
            else:
                self.META_DATA = self.META_DATA[
                    self.META_DATA["ECG_SUBSET"].apply(lambda x: isinstance(x, list) and ecg_subset in x)
                ]

        if self.cancers:
            pattern = "|".join(self.cancers)
            self.META_DATA = self.META_DATA[self.META_DATA["CANCER_SITE_NAME"].str.contains(pattern, na=False)]

        if tabular_columns_to_use:
            columns_to_load = ["ECG_PATH", "PAT_ID"] + tabular_columns_to_use
            self.TABULAR_DATA = pd.read_csv(os.path.join(DEIDPATH, TABULAR_FULL_CSV), usecols=columns_to_load)
        else:
            self.TABULAR_DATA = pd.DataFrame()

        cvd_flag = "" if include_cvd_drugs else "_NO_CVD"
        if self.time_tabular_features:
            if self.cumulative:
                tt_file = "TABULAR_TIME_DATA_FULL_CUMULATIVE_NO_ICI.csv"
            elif self.anth_holdout:
                tt_file = f"TABULAR_TIME_DATA_W_RADIATION_NO_ANTH{cvd_flag}.csv"
            else:
                tt_file = f"TABULAR_TIME_DATA_W_RADIATION_NO_ICI{cvd_flag}.csv"
            self.TABULAR_TIME_DATA = pd.read_csv(os.path.join(DEIDPATH, tt_file))

        self.PATIENT_IDS = self.META_DATA["PAT_ID"]
        key_cols = ["PAT_ID", "ECG_PATH"] + [c for c in self._extra_key_columns if c in self.META_DATA.columns]
        path_cols = ["ECG_PATH", "PAT_ID", "ECG_TIME_SINCE"] + [c for c in self._extra_path_columns if c in self.META_DATA.columns]
        self.ECG_PAT_KEY = self.META_DATA[key_cols].copy()
        self.ECG_PAT_KEY["PAT_ID_ENC"] = LabelEncoder().fit_transform(self.ECG_PAT_KEY["PAT_ID"])
        self.ECG_12_LEAD_PATHS = self.META_DATA[path_cols].copy()

        self.default_ecg = torch.zeros((12, 2500), dtype=torch.float32) if twelve_lead else torch.zeros((1, 2500), dtype=torch.float32)
        self.ECG_12_LEAD_PATHS = self.ECG_12_LEAD_PATHS[
            self.ECG_12_LEAD_PATHS["ECG_PATH"].notna() & (self.ECG_12_LEAD_PATHS["ECG_PATH"] != "nan")
        ]
        self.ECG_PAT_KEY = self.ECG_PAT_KEY[self.ECG_PAT_KEY["ECG_PATH"].isin(self.ECG_12_LEAD_PATHS["ECG_PATH"])]

        self.FOLLOW_UP_DATA = pd.read_csv(os.path.join(DEIDPATH, FOLLOW_UP_CSV)).drop("PAT_ID", axis=1, errors="ignore")
        valid_patient_ids = set(self.ECG_12_LEAD_PATHS["PAT_ID"]).intersection(set(self.PATIENT_IDS))
        self.PATIENT_IDS = self.PATIENT_IDS[self.PATIENT_IDS.isin(valid_patient_ids)].reset_index(drop=True)
        self.default_empty_label_df = pd.DataFrame(columns=["ECG_PATH", "DISEASE", "YEAR", "LABEL"])

        if self.relabeled_step:
            self.LABEL_DATA = pd.read_csv(os.path.join(DEIDPATH, f"{path_to_relabeled}.csv"))
        else:
            if surrogate_test:
                lbl_file = LABELS_SURROGATE_CSV
            elif predict_cancer:
                lbl_file = LABELS_MORTALITY_CSV if mortality else LABELS_FIRST_CANCER_CSV
                self.LABEL_DATA_CVDS = pd.read_csv(os.path.join(DEIDPATH, LABELS_DEFAULT_CSV))
            else:
                lbl_file = LABELS_DEFAULT_CSV
            self.LABEL_DATA = pd.read_csv(os.path.join(DEIDPATH, lbl_file))
            self.LABEL_DATA = self.LABEL_DATA[self.LABEL_DATA["PAT_ID"].isin(valid_patient_ids)].drop("PAT_ID", axis=1)
            self.LABEL_DATA = self.LABEL_DATA[
                self.LABEL_DATA["DISEASE"].isin(self.labels) & (self.LABEL_DATA["YEAR"] <= self.years[-1])
            ].copy()
            self.LABEL_DATA["LABEL"] = 1

            ecgs = self.ECG_PAT_KEY["ECG_PATH"].unique()
            diseases = self.LABEL_DATA["DISEASE"].unique()
            template = pd.DataFrame(list(product(ecgs, diseases, self.years)), columns=["ECG_PATH", "DISEASE", "YEAR"])

            first_dx = (
                self.LABEL_DATA[~self.LABEL_DATA["DISEASE"].isin(self.event_labels)]
                .groupby(["ECG_PATH", "DISEASE"])["YEAR"]
                .min()
                .reset_index()
                .rename(columns={"YEAR": "disease_start_year"})
            )
            disease_df = template[template["DISEASE"].isin(first_dx["DISEASE"])].merge(first_dx, on=["ECG_PATH", "DISEASE"], how="left")
            disease_df["LABEL"] = (disease_df["YEAR"].astype(float) >= disease_df["disease_start_year"]).astype(int)
            disease_df = disease_df.drop(columns="disease_start_year")

            event_df = template[template["DISEASE"].isin(self.event_labels)].merge(
                self.LABEL_DATA[self.LABEL_DATA["DISEASE"].isin(self.event_labels)],
                on=["ECG_PATH", "DISEASE", "YEAR"],
                how="left",
            )
            event_df["LABEL"] = (event_df["LABEL"] == 1).astype(int)
            self.LABEL_DATA = pd.concat([disease_df, event_df], ignore_index=True)

        if not self.TABULAR_DATA.empty or self.time_tabular_features:
            if not self.TABULAR_DATA.empty:
                self.TABULAR_DATA = self._featurize_tabular_data(self.TABULAR_DATA)
                self.tabular_lookup = {
                    row["ECG_PATH"]: row.drop(["ECG_PATH", "PAT_ID"]).values.astype(np.float32)
                    for _, row in self.TABULAR_DATA.iterrows()
                }
            if self.time_tabular_features:
                t0 = time.time()
                def _sort_key(col_name):
                    if "_" in col_name:
                        drug, yr_s = col_name.rsplit("_", 1)
                        try:
                            return (drug, int(yr_s))
                        except ValueError:
                            return (drug, 0)
                    return (col_name, 0)

                self.TABULAR_TIME_DATA = self.TABULAR_TIME_DATA[sorted(self.TABULAR_TIME_DATA.columns.tolist(), key=_sort_key)]
                self.TABULAR_TIME_DATA = self._featurize_tabular_data(self.TABULAR_TIME_DATA)
                self.column_indices_by_year, self.indices_of_historical, self.indices_of_future = self._get_column_indices_by_years()
                self.tabular_time_lookup = self.get_tabular_time_lookup()
                print(f"Prepared time-varying treatment lookups in {time.time() - t0:.2f}s")

        if counterfactual_model and not relabeled_step and hasattr(self, "TABULAR_TIME_DATA"):
            self.treatment_label_lookup, _ = self._treatment_tensor_lookup()
        elif counterfactual_model and not relabeled_step:
            self.treatment_label_lookup = {}
            self.num_treatments_used = 0

        self.transform_registry = {
            "normalize": normalize,
            "just_mVs": just_mVs,
            "normalize_v2": normalize_v2,
            "normalize_v3": normalize_v3,
            "scale": scale,
            "zero_mode": zero_mode,
            "extract_median_beat": extract_median_beat,
            "butter_band": butter_band,
            "butter_highpass": butter_highpass,
            "butter_lowpass": butter_lowpass,
            "neurokit_filter": neurokit_filter,
            "notch": notch,
            "upsample_ecg": upsample_ecg,
            "ecg_fm_second_segment_preprocessing": ecg_fm_second_segment_preprocessing,
            "ecg_fm_simpler": ecg_fm_simpler,
        }
        self.ecg_12_transform_funcs = [self.transform_registry[name] for name in ecg_12_transforms]

        self.label_lookup = {ecgid: df.reset_index(drop=True) for ecgid, df in self.LABEL_DATA.groupby("ECG_PATH")}
        if self.mask_cvd:
            self.LABEL_DATA_CVDS["LABEL"] = 1
            self.first_cvd_lookup = (
                self.LABEL_DATA_CVDS[(self.LABEL_DATA_CVDS["DISEASE"].isin(self.diseases_to_mask)) & (self.LABEL_DATA_CVDS["LABEL"] == 1)]
                .groupby("ECG_PATH")["YEAR"]
                .min()
                .to_dict()
            )
        if self.likelihood_loss:
            self._precompute_likelihood_label_tensors()
        else:
            self._precompute_label_tensors(unmask=self.relabeled_step, mask_cvd=self.mask_cvd, diseases_to_mask=self.diseases_to_mask)

        print(f"Dataset initialized: {len(set(self.PATIENT_IDS)):,} patients, {len(self.ECG_12_LEAD_PATHS):,} ECGs.")

    def _preprocess_metadata_hook(self):
        pass

    def __len__(self):
        return len(self.ECG_PAT_KEY)

    def _featurize_tabular_data(self, data):
        self.uses_tabular_data = True
        data = data.drop(columns=["Unnamed: 0", "Unnamed: 0.1"], errors="ignore")
        for col in data.columns:
            if data[col].isna().any():
                if data[col].dtype == "object":
                    data[col] = data[col].fillna("missing")
                else:
                    data[col] = data[col].fillna(data[col].mean())

        string_cols = data.select_dtypes(include=["object"]).columns
        non_num_cols = [
            c for c in string_cols
            if c not in ("PAT_ID", "ECG_PATH") and not pd.to_numeric(data[c], errors="coerce").notna().all()
        ]
        for col in data.columns:
            if col not in non_num_cols and col not in ("ECG_PATH", "PAT_ID"):
                data[col] = pd.to_numeric(data[col], errors="coerce")

        data = pd.get_dummies(data, columns=non_num_cols, drop_first=False)
        for col in data.select_dtypes(include=["number"]).columns:
            if col == "PAT_ID":
                continue
            uvals = data[col].dropna().unique()
            if len(uvals) <= 2 and set(uvals).issubset({0, 1}):
                continue
            std = data[col].std()
            data[col] = ((data[col] - data[col].mean()) / std) if (pd.notna(std) and std > 0) else 0.0

        return data[data["ECG_PATH"].isin(set(self.ECG_PAT_KEY["ECG_PATH"].unique()))]

    def get_tabular_time_lookup(self):
        df = self.TABULAR_TIME_DATA
        feats = df.drop(columns=["ECG_PATH", "PAT_ID"], errors="ignore").astype(np.float32).values
        return dict(zip(df["ECG_PATH"].values, feats))

    def _treatment_tensor_lookup(self):
        t_cols = [c for c in self.TABULAR_TIME_DATA.columns if re.match(r".*_\d+$", c)]
        t_names = sorted({"_".join(c.split("_")[:-1]) for c in t_cols})
        self.num_treatments_used = len(t_names)
        lookup = {}
        for _, row in self.TABULAR_TIME_DATA.iterrows():
            tensor = np.zeros((len(t_names), len(self.years)), dtype=np.float32)
            for ti, tname in enumerate(t_names):
                for yr in self.years:
                    col = f"{tname}_{yr}"
                    if col in self.TABULAR_TIME_DATA.columns and pd.notna(row[col]):
                        tensor[ti, yr - 1] = row[col]
            lookup[row["ECG_PATH"]] = torch.tensor(tensor, dtype=torch.float32)
        return lookup, t_names

    def _get_column_indices_by_years(self):
        df = self.TABULAR_TIME_DATA.drop(columns=["ECG_PATH", "PAT_ID"], errors="ignore")
        col_suffixes = pd.to_numeric(df.columns.str.extract(r"_(-?\d+)$")[0], errors="coerce")
        years_to_add = ([0] + self.years) if self.historical_features_in_baseline else self.years
        col_to_idx = {col: i for i, col in enumerate(df.columns)}
        column_indices = {
            yr: [col_to_idx[c] for c in df.columns[(col_suffixes == yr) if self.cumulative else (col_suffixes <= yr)]]
            for yr in years_to_add
        }
        drug_names = sorted({re.sub(r"_-?\d+$", "", c) for c in df.columns if re.search(r"_-?\d+$", c)})
        indices_hist, indices_fut = {}, {}
        for n, drug in enumerate(drug_names):
            indices_hist[n], indices_fut[n] = {}, {}
            sub = df.filter(like=drug)
            suf = pd.to_numeric(sub.columns.str.extract(r"_(-?\d+)$")[0], errors="coerce")
            for yr in years_to_add:
                if self.cumulative:
                    indices_hist[n][yr], indices_fut[n][yr] = [], []
                else:
                    indices_hist[n][yr] = [sub.columns.get_loc(c) for c in sub.columns[suf < 0]]
                    indices_fut[n][yr] = [sub.columns.get_loc(c) for c in sub.columns[(suf >= 0) & (suf < yr)]]
        return column_indices, indices_hist, indices_fut

    def _precompute_likelihood_label_tensors(self):
        lbl_dir = os.path.join(HEADPATH, PRECOMPUTED_LABELS_SUBDIR)
        os.makedirs(lbl_dir, exist_ok=True)
        label_path = os.path.join(
            lbl_dir,
            f"LABEL_lookup_dicts_{self.age_group}_{self.ecg_subset}_{self.sample_propn}_{len(self.years)}_years_ending_{self.years[-1]}_{len(self.labels)}_for_likelihood_{self.anth_holdout}.pt",
        )
        if Path(label_path).exists() and self.use_saved:
            data = torch.load(label_path)
            self.label_tensor_lookup = data["label_tensor_lookup"]
            self.censoring_mask_lookup = data["censoring_mask_lookup"]
            self.censoring_mask_testing_lookup = data["censoring_mask_testing_lookup"]
            self.times_lookup = data["times_lookup"]
            self.event_lookup = data["event_lookup"]
            return

        self.label_tensor_lookup, self.censoring_mask_lookup, self.censoring_mask_testing_lookup = {}, {}, {}
        self.times_lookup, self.event_lookup = {}, {}
        self.follow_up_lookup = self.FOLLOW_UP_DATA.groupby("ECG_PATH")["YEAR_FU"].min().to_dict()
        empty_pivot = pd.DataFrame(0, index=self.labels, columns=range(1, len(self.years) + 1))
        bin_starts = [0] + self.years[:-1]

        for ecg_id in set(self.ECG_PAT_KEY["ECG_PATH"].unique()):
            label_data = self.label_lookup.get(ecg_id, self.default_empty_label_df)
            year_fu = self.follow_up_lookup.get(ecg_id, np.nan)
            if label_data is None or label_data.empty:
                pivot = empty_pivot.copy()
            else:
                ld = label_data.drop(columns=["PAT_ID", "ECG_PATH"], errors="ignore")
                pivot = empty_pivot.copy() if ld.empty else ld.pivot(index="DISEASE", columns="YEAR", values="LABEL").fillna(0).reindex(index=self.labels, columns=self.years, fill_value=0)

            label_tensor = torch.from_numpy(pivot.values).long()
            last_year = 0 if np.isnan(year_fu) else max(0, min(int(np.floor(year_fu)), self.years[-1]))
            censoring_tensor = torch.ones_like(label_tensor)
            censoring_test_tensor = torch.ones_like(label_tensor)
            for col_idx, start in enumerate(bin_starts):
                if last_year < start:
                    censoring_tensor[:, col_idx] = 0
                    censoring_test_tensor[:, col_idx] = 0

            if not (label_data is None or label_data.empty):
                for _, row in label_data[(label_data["YEAR"] <= self.years[0]) & (label_data["LABEL"] == 1)].iterrows():
                    if row["DISEASE"] in self.labels:
                        censoring_test_tensor[self.labels.index(row["DISEASE"]), :] = 0

            event_mask = label_tensor == 1
            censor_mask = censoring_test_tensor == 0
            time_val = torch.full((self.num_diseases,), -1, dtype=torch.long)
            event_val = torch.zeros((self.num_diseases,), dtype=torch.long)
            event_exists = event_mask.any(dim=1)
            first_event = torch.where(event_exists, event_mask.float().argmax(dim=1), torch.tensor(-1))
            censor_exists = censor_mask.any(dim=1)
            first_censor = torch.where(censor_exists, censor_mask.to(torch.int).argmax(dim=1), torch.tensor(-1))
            time_val[event_exists] = first_event[event_exists]
            event_val[event_exists] = 1
            no_ev = (~event_exists) & censor_exists
            time_val[no_ev] = first_censor[no_ev]

            self.label_tensor_lookup[ecg_id] = label_tensor
            self.censoring_mask_lookup[ecg_id] = censoring_tensor
            self.censoring_mask_testing_lookup[ecg_id] = censoring_test_tensor
            self.times_lookup[ecg_id] = torch.clamp(time_val, min=-1, max=self.years[-1])
            self.event_lookup[ecg_id] = event_val

        torch.save({
            "label_tensor_lookup": self.label_tensor_lookup,
            "censoring_mask_lookup": self.censoring_mask_lookup,
            "censoring_mask_testing_lookup": self.censoring_mask_testing_lookup,
            "times_lookup": self.times_lookup,
            "event_lookup": self.event_lookup,
        }, label_path)

    def _precompute_label_tensors(self, unmask=False, mask_cvd=False, diseases_to_mask=None):
        lbl_dir = os.path.join(HEADPATH, PRECOMPUTED_LABELS_SUBDIR)
        os.makedirs(lbl_dir, exist_ok=True)
        label_path = os.path.join(
            lbl_dir,
            f"LABEL_lookup_dicts_{self.age_group}_{self.ecg_subset}_{self.sample_propn}_{len(self.years)}_years_ending_{self.years[-1]}_{len(self.labels)}_w_test_censor_{self.anth_holdout}.pt",
        )
        if Path(label_path).exists() and self.use_saved:
            data = torch.load(label_path)
            self.label_tensor_lookup = data["label_tensor_lookup"]
            self.censoring_mask_lookup = data["censoring_mask_lookup"]
            self.censoring_mask_testing_lookup = data["censoring_mask_testing_lookup"]
            return

        self.label_tensor_lookup, self.censoring_mask_lookup, self.censoring_mask_testing_lookup = {}, {}, {}
        self.follow_up_lookup = self.FOLLOW_UP_DATA.groupby("ECG_PATH")["YEAR_FU"].min().to_dict()
        empty_pivot = pd.DataFrame(0, index=self.labels, columns=range(1, len(self.years) + 1))
        bin_starts = [0] + self.years[:-1]

        for ecg_id in set(self.ECG_PAT_KEY["ECG_PATH"].unique()):
            label_data = self.label_lookup.get(ecg_id, self.default_empty_label_df)
            year_fu = self.follow_up_lookup.get(ecg_id, np.nan)
            if label_data is None or label_data.empty:
                pivot = empty_pivot.copy()
            else:
                ld = label_data.drop(columns=["PAT_ID", "ECG_PATH"], errors="ignore")
                pivot = empty_pivot.copy() if ld.empty else ld.pivot_table(index="DISEASE", columns="YEAR", values="LABEL", aggfunc="mean").fillna(0).reindex(index=self.labels, columns=self.years, fill_value=0)

            label_tensor = torch.from_numpy(pivot.values).float()
            last_year = 0 if np.isnan(year_fu) else max(0, min(int(np.floor(year_fu)), self.years[-1]))
            censoring_tensor = torch.ones_like(label_tensor)
            censoring_test_tensor = torch.ones_like(label_tensor)

            if not unmask:
                for col_idx, start in enumerate(bin_starts):
                    if last_year < start:
                        censoring_tensor[:, col_idx] = 0
                        censoring_test_tensor[:, col_idx] = 0
                if not (label_data is None or label_data.empty):
                    for _, row in label_data[(label_data["YEAR"] < self.years[0]) & (label_data["LABEL"] == 1)].iterrows():
                        if row["DISEASE"] in self.labels:
                            censoring_test_tensor[self.labels.index(row["DISEASE"]), :] = 0

            if mask_cvd:
                first_cvd_year = self.first_cvd_lookup.get(ecg_id, np.inf)
                for col_idx, start in enumerate(bin_starts):
                    if start >= first_cvd_year:
                        censoring_tensor[:, col_idx] = 0
                        censoring_test_tensor[:, col_idx] = 0

            self.label_tensor_lookup[ecg_id] = label_tensor
            self.censoring_mask_lookup[ecg_id] = censoring_tensor
            self.censoring_mask_testing_lookup[ecg_id] = censoring_test_tensor

        torch.save({
            "label_tensor_lookup": self.label_tensor_lookup,
            "censoring_mask_lookup": self.censoring_mask_lookup,
            "censoring_mask_testing_lookup": self.censoring_mask_testing_lookup,
        }, label_path)

    def load_twelve_lead_ecg(self, path):
        return np.load(path).astype(np.float32)

    def load_single_lead_ecg(self, path):
        return np.load(path)[0, :].astype(np.float32)

    def get_pat_id_for_ecg(self, idx):
        return self.ECG_PAT_KEY["PAT_ID_ENC"].iloc[idx]

    def get_ecg_id_for_ecg_idx(self, idx):
        return self.ECG_PAT_KEY["ECG_PATH"].iloc[idx]

    def get_ecg_time_for_ecg_idx(self, idx):
        return self.ECG_12_LEAD_PATHS["ECG_TIME_SINCE"].iloc[idx]

    def __getitem__(self, idx):
        ecg_id = self.get_ecg_id_for_ecg_idx(idx)
        sample = {
            "ecg_id": torch.tensor(idx, dtype=torch.float32),
            "pat_id": torch.tensor(self.get_pat_id_for_ecg(idx), dtype=torch.float32),
            "days_since": torch.tensor(self.get_ecg_time_for_ecg_idx(idx), dtype=torch.float32),
            "tabular_baseline_data": torch.tensor(self.tabular_lookup[ecg_id]) if (self.uses_tabular_data and not self.TABULAR_DATA.empty) else torch.empty(0),
            "tabular_data": torch.tensor(self.tabular_time_lookup[ecg_id]) if (self.uses_tabular_data and self.time_tabular_features) else torch.empty(0),
        }
        if self.counterfactual_model and not self.relabeled_step and ecg_id in self.treatment_label_lookup:
            sample["treatments"] = self.treatment_label_lookup[ecg_id]

        filepath = os.path.join(HEADPATH, ECG_NPY_SUBDIR, ecg_id.replace(".csv", ".npy"))
        ecg = self.load_twelve_lead_ecg(filepath) if self.twelve_lead else self.load_single_lead_ecg(filepath)
        for func in self.ecg_12_transform_funcs:
            ecg = func(ecg, sampling_rate=250)
        sample["twelve_lead_ecg"] = torch.from_numpy(ecg).float()
        sample["label"] = self.label_tensor_lookup[ecg_id]
        sample["censoring_mask"] = self.censoring_mask_lookup[ecg_id]
        sample["censoring_test_mask"] = self.censoring_mask_testing_lookup[ecg_id]
        if self.likelihood_loss:
            sample["event_times"] = self.times_lookup[ecg_id]
            sample["event_indicators"] = self.event_lookup[ecg_id]
        return sample


class CardioOncModule:
    """Patient-level train/val/test and treatment-holdout split manager."""

    dataset_cls = CardioOncDataset

    def __init__(
        self,
        twelve_lead=True,
        event_labels=None,
        labels=None,
        years=None,
        ecg_12_transforms=None,
        tabular_columns_to_use=None,
        age_group="all",
        ecg_subset="all",
        cancers=None,
        since="CANCER",
        ici_holdout=True,
        anth_holdout=False,
        trastuzumab_holdout=True,
        batch_size=64,
        val_split=0.1,
        test_split=0.20,
        random_seed=42,
        sample_propn=1.0,
        use_saved=False,
        num_workers=2,
        time_tabular_features=False,
        cumulative=False,
        historical_features_in_baseline=False,
        include_cvd_drugs=True,
        likelihood_loss=False,
        counterfactual_model=True,
        counterfactual_model_into_relabeled_outcome=False,
        relabeled_step=False,
        path_to_relabeled="",
        drop_peds=True,
        surrogate_test=False,
        predict_cancer=False,
        mortality=False,
        mask_cvd=False,
        diseases_to_mask=None,
        replace_ICI_holdout_with=None,
    ):
        self.twelve_lead = twelve_lead
        self.event_labels = list(event_labels) if event_labels is not None else []
        self.labels = list(labels) if labels is not None else []
        self.years = list(years) if years is not None else []
        self.ecg_12_transforms = list(ecg_12_transforms) if ecg_12_transforms is not None else []
        self.tabular_columns_to_use = list(tabular_columns_to_use) if tabular_columns_to_use is not None else []
        self.age_group = age_group
        self.ecg_subset = ecg_subset
        self.cancers = list(cancers) if cancers is not None else []
        self.ici_holdout = ici_holdout
        self.anth_holdout = anth_holdout
        self.trastuzumab_holdout = trastuzumab_holdout
        self.batch_size = batch_size
        self.val_split = val_split
        self.test_split = test_split
        self.random_seed = random_seed
        self.since = since
        self.sample_propn = sample_propn
        self._setup_complete = False
        self.use_saved = use_saved
        self.num_workers = num_workers
        self.time_tabular_features = time_tabular_features
        self.cumulative = cumulative
        self.historical_features_in_baseline = historical_features_in_baseline
        self.include_cvd_drugs = include_cvd_drugs
        self.likelihood_loss = likelihood_loss
        self.counterfactual_model = counterfactual_model
        self.counterfactual_model_into_relabeled_outcome = counterfactual_model_into_relabeled_outcome
        self.relabeled_step = relabeled_step
        self.path_to_relabeled = path_to_relabeled
        self.drop_peds = drop_peds
        self.surrogate_test = surrogate_test
        self.predict_cancer = predict_cancer
        self.mortality = mortality
        self.mask_cvd = mask_cvd
        self.diseases_to_mask = list(diseases_to_mask) if diseases_to_mask is not None else []
        self.replace_ICI_holdout_with = replace_ICI_holdout_with

    def setup(self, stage=None):
        if self._setup_complete:
            return
        self.dataset = self.dataset_cls(
            twelve_lead=self.twelve_lead,
            event_labels=self.event_labels,
            labels=self.labels,
            years=self.years,
            ecg_12_transforms=self.ecg_12_transforms,
            tabular_columns_to_use=self.tabular_columns_to_use,
            age_group=self.age_group,
            ecg_subset=self.ecg_subset,
            cancers=self.cancers,
            since=self.since,
            sample_propn=self.sample_propn,
            use_saved=self.use_saved,
            time_tabular_features=self.time_tabular_features,
            cumulative=self.cumulative,
            historical_features_in_baseline=self.historical_features_in_baseline,
            anth_holdout=self.anth_holdout,
            include_cvd_drugs=self.include_cvd_drugs,
            likelihood_loss=self.likelihood_loss,
            counterfactual_model=self.counterfactual_model,
            relabeled_step=self.relabeled_step,
            path_to_relabeled=self.path_to_relabeled,
            drop_peds=self.drop_peds,
            surrogate_test=self.surrogate_test,
            predict_cancer=self.predict_cancer,
            mortality=self.mortality,
            mask_cvd=self.mask_cvd,
            diseases_to_mask=self.diseases_to_mask,
            random_seed=self.random_seed,
        )
        all_patient_ids = self.dataset.ECG_PAT_KEY["PAT_ID"].to_numpy()
        unique_patient_ids = np.unique(all_patient_ids)

        if self.ici_holdout:
            ici_col = self.replace_ICI_holdout_with or "ICI_THERAPY"
            ici_holdout_set = self.dataset.META_DATA[self.dataset.META_DATA[ici_col]]["PAT_ID"].unique()
            unique_patient_ids = sorted(set(unique_patient_ids) - set(ici_holdout_set))
        if self.anth_holdout:
            anth_holdout_set = self.dataset.META_DATA[self.dataset.META_DATA["ANTHRACYCLINES"]]["PAT_ID"].unique()
            unique_patient_ids = sorted(set(unique_patient_ids) - set(anth_holdout_set))
        if self.trastuzumab_holdout:
            traz_path = os.path.join(DEIDPATH, TRASTUZUMAB_PTS_CSV)
            traz_holdout_set = pd.read_csv(traz_path)["PAT_UUID"].unique() if os.path.exists(traz_path) else np.array([])
            unique_patient_ids = sorted(set(unique_patient_ids) - set(traz_holdout_set))

        train_pats, temp_pats = train_test_split(unique_patient_ids, test_size=self.val_split + self.test_split, random_state=self.random_seed)
        val_pats, test_pats = train_test_split(temp_pats, test_size=1.0 - self.val_split / (self.val_split + self.test_split), random_state=self.random_seed)

        indices = np.arange(len(all_patient_ids))
        train_indices = indices[np.isin(all_patient_ids, list(set(train_pats)))]
        val_indices = indices[np.isin(all_patient_ids, list(set(val_pats)))]
        test_indices = indices[np.isin(all_patient_ids, list(set(test_pats)))]

        splits_dir = os.path.join(HEADPATH, PRECOMPUTED_SPLITS_SUBDIR)
        os.makedirs(splits_dir, exist_ok=True)
        save_dict = {"train": train_indices, "val": val_indices, "test": test_indices}

        self.train = torch.utils.data.Subset(self.dataset, train_indices)
        self.val = torch.utils.data.Subset(self.dataset, val_indices)
        self.test = torch.utils.data.Subset(self.dataset, test_indices)
        if self.ici_holdout:
            ici_idx = indices[np.isin(all_patient_ids, list(set(ici_holdout_set)))]
            self.ici = torch.utils.data.Subset(self.dataset, ici_idx)
            save_dict["ici"] = ici_idx
        if self.anth_holdout:
            anth_idx = indices[np.isin(all_patient_ids, list(set(anth_holdout_set)))]
            self.anthracyklines = torch.utils.data.Subset(self.dataset, anth_idx)
            save_dict["anth"] = anth_idx
        if self.trastuzumab_holdout:
            traz_idx = indices[np.isin(all_patient_ids, list(set(traz_holdout_set)))]
            self.trastuzumab = torch.utils.data.Subset(self.dataset, traz_idx)
            save_dict["traz"] = traz_idx

        if self.sample_propn == 1.0 and self.age_group == "all":
            np.savez(os.path.join(splits_dir, f"patient_split_indices_{self.anth_holdout}_{self.trastuzumab_holdout}.npz"), **save_dict)

        self._setup_complete = True

    def train_dataloader(self):
        return create_data_loader(self.train, batch_size=self.batch_size, num_workers=self.num_workers, drop_last=True)

    def val_dataloader(self):
        return create_data_loader(self.val, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def test_dataloader(self):
        return create_data_loader(self.test, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def ici_dataloader(self):
        return create_data_loader(self.ici, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def anth_dataloader(self):
        return create_data_loader(self.anthracyklines, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def traz_dataloader(self):
        return create_data_loader(self.trastuzumab, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def get_dataset(self):
        return self.dataset
