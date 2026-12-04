"""Build 3 large zero-leakage domain DAGs (>=33 multi-parent targets across Medicine, Finance,
and Industrial Power Grids) + Auditable Verbatim JSONL Markov Blanket Prior Extraction!

Directly resolves Red-Team F1, F3, F6, M8:
- ZERO silent target dropping (ALL multi-parent targets queried & evaluated; empty reply -> pi=0).
- Neutral dictionary definitions only (NO "true underlying", "upstream/downstream", or "report" hints).
- Strict JSON MB prompt aligned 100% with Markov Blanket discovery.
- Every prompt, variable definition, raw response, model ID, timestamp, and repeat agreement is
  recorded verbatim in `data/priors/raw_llm_audit_log.jsonl` (ZERO opaque "cleaning"!).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import parse_bif
from src.llm_prior import query_deepseek_mb_auditable

DATA_DIR = PROJECT_ROOT / "data"
KEY_FILE = Path(r"E:\因果研究\.secrets\deepseek_key.txt")
AUDIT_LOG = DATA_DIR / "priors" / "raw_llm_audit_log.jsonl"
PRIOR_INDEX = DATA_DIR / "priors" / "v3_mb_priors_auditable.json"

# Neutral dictionary descriptions for standard networks (no structural role hints)
STD_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "child": {
        "BirthAsphyxia": "oxygen deficiency at delivery",
        "Disease": "congenital cardiac anomaly diagnosis category",
        "Age": "infant age in days at presentation",
        "LVH": "left ventricular myocardial wall thickening",
        "DuctFlow": "blood flow pattern across the ductus arteriosus",
        "CardiacMixing": "mixing between oxygenated and deoxygenated blood inside heart chambers",
        "LungParench": "alveolar and interstitial lung tissue state",
        "LungFlow": "pulmonary vascular blood flow volume",
        "Sick": "systemic clinical illness severity",
        "HypDistrib": "oxygenation difference between upper and lower body",
        "HypoxiaInO2": "arterial oxygen saturation under supplemental oxygen",
        "CO2": "arterial carbon dioxide partial pressure",
        "ChestXray": "thoracic radiograph image features",
        "Grunting": "audible expiratory respiratory sound",
        "LVHreport": "electrocardiogram documentation of left ventricular hypertrophy",
        "LowerBodyO2": "pulse oximetry reading at lower limb",
        "RUQO2": "pulse oximetry reading at right upper quadrant",
        "CO2Report": "blood gas chart entry for carbon dioxide",
        "XrayReport": "radiology department text summary of chest film",
        "GruntingReport": "nursing observation note of expiratory sound",
    },
    "alarm": {
        "HISTORY": "recorded history of prior cardiovascular events",
        "CVP": "central venous blood pressure",
        "PCWP": "pulmonary capillary wedge pressure",
        "HYPOVOLEMIA": "reduced circulating blood volume",
        "LVEDVOLUME": "left ventricular end-diastolic blood volume",
        "LVFAILURE": "impaired left ventricular systolic contraction",
        "STROKEVOLUME": "blood volume ejected by heart per beat",
        "ERRLOWOUTPUT": "sensor measurement error under low cardiac output",
        "HRBP": "heart rate displayed by arterial blood pressure monitor",
        "HREKG": "heart rate displayed by electrocardiogram monitor",
        "ERRCAUTER": "electrocautery electromagnetic interference",
        "HRSAT": "heart rate displayed by pulse oximeter",
        "INSUFFANESTH": "inadequate depth of general anesthesia",
        "ANAPHYLAXIS": "severe acute allergic hypersensitivity reaction",
        "TPR": "systemic total peripheral vascular resistance",
        "EXPCO2": "end-tidal expired carbon dioxide concentration",
        "KINKEDTUBE": "mechanical bending of endotracheal airway tube",
        "MINVOL": "expired minute respiratory ventilation volume",
        "FIO2": "inspired oxygen fraction setting",
        "PVSAT": "pulmonary venous blood oxygen saturation",
        "SAO2": "systemic arterial blood oxygen saturation",
        "PAP": "pulmonary arterial blood pressure",
        "PULMEMBOLUS": "thromboembolic occlusion of pulmonary artery",
        "SHUNT": "intrapulmonary right-to-left blood shunting",
        "INTUBATION": "endotracheal tube anatomical placement state",
        "PRESS": "airway circuit peak pressure reading",
        "DISCONNECT": "mechanical detachment of breathing circuit",
        "MINVOLSET": "ventilator target minute volume dial setting",
        "VENTMACH": "mechanical ventilator output gas flow",
        "VENTTUBE": "gas flow delivered through breathing tubing",
        "VENTLUNG": "gas ventilation reaching lung bronchi",
        "VENTALV": "effective alveolar gas exchange ventilation",
        "ARTCO2": "arterial blood carbon dioxide tension",
        "CATECHOL": "circulating plasma catecholamine concentration",
        "HR": "physiological heart rate in beats per minute",
        "CO": "cardiac output volume per minute",
        "BP": "systemic arterial blood pressure",
    },
    "insurance": {
        "GoodStudent": "academic honors status of driver",
        "Age": "age group of insured driver",
        "SocioEcon": "household socioeconomic bracket",
        "RiskAversion": "personal propensity to avoid financial or physical risk",
        "VehicleYear": "manufacturing model year of vehicle",
        "ThisCarDam": "physical damage extent to insured vehicle",
        "RuggedAuto": "structural crashworthiness of vehicle body",
        "Accident": "occurrence and severity of traffic collision",
        "MakeModel": "vehicle brand and body class",
        "DrivQuality": "overall on-road driving competence",
        "Mileage": "annual distance driven in miles",
        "Antilock": "presence of antilock braking system",
        "DrivingSkill": "technical vehicle handling ability",
        "SeniorTrain": "completion of advanced driver safety course",
        "ThisCarCost": "repair or replacement cost for insured vehicle",
        "Theft": "occurrence of vehicle theft incident",
        "CarValue": "appraised market value of vehicle",
        "HomeBase": "neighborhood residential area risk tier",
        "AntiTheft": "installed alarm or immobilizer device",
        "PropCost": "total property damage payout cost",
        "OtherCarCost": "repair cost for third-party vehicle",
        "OtherCar": "involvement of a second vehicle in collision",
        "MedCost": "medical treatment expense for driver injuries",
        "Cushioning": "interior cabin passive impact protection",
        "Airbag": "presence of front impact airbags",
        "ILiCost": "bodily injury liability payout to third parties",
        "DrivHist": "prior traffic violations and claims record",
    },
}

# Deeply obfuscated CHILD (shuffled X01..X20, neutral non-identifying clinical phrasing)
OBFUSCATED_CHILD_V3: Dict[str, Tuple[str, str]] = {
    "BirthAsphyxia": ("X17", "perinatal low oxygen event during delivery"),
    "Disease": ("X04", "pediatric structural cardiovascular condition type"),
    "Age": ("X12", "patient chronological age at hospital visit"),
    "LVH": ("X09", "thickening of left cardiac ventricular muscle wall"),
    "DuctFlow": ("X15", "blood flow direction across fetal-to-neonatal vascular channel"),
    "CardiacMixing": ("X02", "mixing of venous and arterial blood inside heart chambers"),
    "LungParench": ("X19", "pulmonary alveolar tissue condition"),
    "LungFlow": ("X06", "pulmonary arterial perfusion rate"),
    "Sick": ("X20", "general systemic illness appearance"),
    "HypDistrib": ("X08", "regional oxygenation disparity between upper and lower extremities"),
    "HypoxiaInO2": ("X14", "systemic blood oxygenation during oxygen supplementation"),
    "CO2": ("X01", "blood dissolved carbon dioxide tension"),
    "ChestXray": ("X11", "thoracic radiographic visual appearance"),
    "Grunting": ("X05", "audible forced expiratory respiratory vocalization"),
    "LVHreport": ("X18", "electrocardiogram chart text regarding ventricular wall thickness"),
    "LowerBodyO2": ("X10", "oximeter saturation number measured on foot"),
    "RUQO2": ("X03", "oximeter saturation number measured on right upper torso"),
    "CO2Report": ("X16", "laboratory chart printout of carbon dioxide tension"),
    "XrayReport": ("X13", "written clinical note summarizing thoracic imaging"),
    "GruntingReport": ("X07", "bedside nursing note documenting respiratory sound"),
}

# 3 Large Zero-Leakage Custom Domain DAGs (18 nodes each, 11 multi-parent targets each -> 33 targets total!)
CUSTOM_DAGS_V3: Dict[str, Dict[str, Tuple[List[str], str]]] = {
    "sepsis_aki_18": {
        "Elderly": ([], "patient age above 70 years"),
        "DiabetesMellitus": ([], "history of type 2 diabetes mellitus"),
        "ChronicKidneyDis": (["Elderly", "DiabetesMellitus"], "baseline reduced glomerular filtration rate"),
        "InfectionLoad": ([], "bacterial virulence and primary infection burden"),
        "SystemicInflamm": (["InfectionLoad", "Elderly"], "systemic inflammatory cytokine elevation"),
        "CapillaryLeak": (["SystemicInflamm", "DiabetesMellitus"], "microvascular endothelial fluid leakage"),
        "IntravascDepletion": (["CapillaryLeak", "InfectionLoad"], "effective arterial blood volume deficit"),
        "VasopressorDose": (["SystemicInflamm", "IntravascDepletion"], "norepinephrine infusion rate"),
        "MeanArterialPress": (["IntravascDepletion", "SystemicInflamm", "VasopressorDose"], "mean arterial blood pressure"),
        "NephrotoxicAbx": (["InfectionLoad"], "administration of vancomycin or aminoglycoside antibiotics"),
        "RenalHypoperfusion": (["MeanArterialPress", "ChronicKidneyDis"], "decreased renal cortical blood perfusion"),
        "TubularInjury": (["RenalHypoperfusion", "NephrotoxicAbx", "SystemicInflamm"], "acute renal tubular epithelial cell necrosis"),
        "FluidOverload": (["CapillaryLeak", "TubularInjury"], "cumulative positive fluid balance"),
        "Hyperkalemia": (["TubularInjury", "ChronicKidneyDis"], "elevated serum potassium concentration"),
        "SerumCreatinine": (["TubularInjury", "ChronicKidneyDis"], "elevated serum creatinine level"),
        "Oliguria": (["RenalHypoperfusion", "TubularInjury"], "low hourly urine volume"),
        "PulmonaryEdema": (["FluidOverload", "CapillaryLeak"], "extravascular alveolar lung fluid"),
        "DialysisNeed": (["SerumCreatinine", "Oliguria", "Hyperkalemia", "FluidOverload"], "initiation of renal replacement dialysis"),
    },
    "sme_credit_18": {
        "MacroDownturn": ([], "regional GDP growth contraction"),
        "InterestRateHike": (["MacroDownturn"], "central bank benchmark lending rate increase"),
        "SectorVolatility": (["MacroDownturn"], "demand fluctuation in firm industry"),
        "FounderExp": ([], "management tenure of firm founder"),
        "CustomerConc": ([], "revenue share from top three buyers"),
        "InternalControl": (["FounderExp"], "accounting governance and audit rigor"),
        "RevenueDrop": (["MacroDownturn", "SectorVolatility", "CustomerConc"], "annual operating sales decline"),
        "ReceivableDelay": (["MacroDownturn", "CustomerConc", "InternalControl"], "average accounts receivable collection days"),
        "FinancingCost": (["InterestRateHike", "ShortTermDebt"], "annualized interest expense burden"),
        "OperatingCashflow": (["RevenueDrop", "ReceivableDelay", "InternalControl"], "net operating cash inflow"),
        "ShortTermDebt": (["InternalControl", "OperatingCashflow"], "ratio of short-term debt to working capital"),
        "CollateralVal": (["MacroDownturn", "InterestRateHike"], "market appraisal value of pledged collateral"),
        "TaxArrears": (["OperatingCashflow", "InternalControl"], "overdue corporate tax obligations"),
        "PayrollDelay": (["OperatingCashflow", "ShortTermDebt"], "delayed employee salary payment"),
        "CreditUtilRate": (["ShortTermDebt", "OperatingCashflow", "FinancingCost"], "revolving credit line utilization ratio"),
        "ExternalLawsuit": (["ReceivableDelay", "ShortTermDebt", "TaxArrears"], "supplier or creditor commercial litigation"),
        "LoanDefault": (["OperatingCashflow", "ShortTermDebt", "FinancingCost", "CollateralVal"], "90-day delinquency on bank loan"),
        "LossGivenDefault": (["LoanDefault", "CollateralVal", "ExternalLawsuit"], "net unrecovered lender loss after default"),
    },
    "smartgrid_fault_18": {
        "AmbientTemp": ([], "outdoor ambient air temperature"),
        "StormSeverity": ([], "wind gust and lightning storm intensity"),
        "EquipAge": ([], "service age of substation transformer and cable"),
        "PeakDemand": (["AmbientTemp"], "regional electrical load demand"),
        "MaintQuality": ([], "preventive maintenance inspection score"),
        "LineLoading": (["PeakDemand", "StormSeverity"], "percentage of rated thermal feeder current"),
        "InsulationWear": (["EquipAge", "MaintQuality", "AmbientTemp"], "dielectric insulation degradation level"),
        "TreeContact": (["StormSeverity", "MaintQuality"], "vegetation contact with overhead conductor"),
        "TransformerHeat": (["LineLoading", "AmbientTemp", "InsulationWear"], "transformer winding hot-spot temperature"),
        "PartialDischarge": (["InsulationWear", "TransformerHeat"], "high-frequency electrical micro-discharge activity"),
        "ShortCircuit": (["TreeContact", "PartialDischarge", "LineLoading"], "phase-to-ground or phase-to-phase fault current"),
        "VoltageSag": (["ShortCircuit", "LineLoading"], "transient bus voltage magnitude dip"),
        "HarmonicDistort": (["TransformerHeat", "LineLoading"], "total harmonic waveform distortion"),
        "RelayTrip": (["ShortCircuit", "VoltageSag"], "protective circuit breaker relay activation"),
        "BackupGenStart": (["RelayTrip", "VoltageSag"], "automatic startup of standby microgrid generator"),
        "FeederOutage": (["RelayTrip", "BackupGenStart"], "customer power supply interruption event"),
        "EquipmentDamage": (["ShortCircuit", "TransformerHeat", "RelayTrip"], "permanent hardware failure of grid component"),
        "RepairDuration": (["EquipmentDamage", "StormSeverity", "FeederOutage"], "hours required to restore power service"),
    },
}

# Note: verify DAG acyclicity of `sme_credit_18`! FinancingCost has parent ShortTermDebt,
# and CreditUtilRate/LoanDefault have parent FinancingCost -> completely acyclic!

REAL_CLINICAL_DESCS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "uci_heart_chd": (
        "CoronaryHeartDisease",
        {
            "age": "patient chronological age in years",
            "sex": "biological sex",
            "cp": "chest pain type reported clinically",
            "trestbps": "resting systolic blood pressure on admission in mm Hg",
            "chol": "serum total cholesterol in mg/dl",
            "fbs": "fasting blood sugar above 120 mg/dl",
            "restecg": "resting electrocardiographic reading",
            "thalach": "maximum heart rate achieved during exercise stress test",
            "exang": "exercise-induced angina symptom",
            "oldpeak": "ST-segment depression induced by exercise relative to rest",
            "slope": "slope of peak exercise ST segment",
            "ca": "number of major vessels colored by fluoroscopy",
            "thal": "thallium myocardial perfusion scan status",
            "CoronaryHeartDisease": "angiographic coronary artery stenosis above 50 percent",
        },
    ),
    "diabetes_progression": (
        "DiseaseProgression",
        {
            "age": "patient age",
            "sex": "biological sex",
            "bmi": "body mass index",
            "bp": "average arterial blood pressure",
            "s1": "total serum cholesterol",
            "s2": "low-density lipoprotein cholesterol",
            "s3": "high-density lipoprotein cholesterol",
            "s4": "total cholesterol to HDL ratio",
            "s5": "log of serum triglycerides level",
            "s6": "fasting blood sugar concentration",
            "DiseaseProgression": "quantitative diabetes disease progression one year after baseline",
        },
    ),
}


def main() -> None:
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    # Save custom 18-node DAGs cleanly
    dag_export = {
        "sepsis_aki_18": {
            "parents": {k: v[0] for k, v in CUSTOM_DAGS_V3["sepsis_aki_18"].items()},
            "descriptions": {k: v[1] for k, v in CUSTOM_DAGS_V3["sepsis_aki_18"].items()},
        },
        "sme_credit_18": {
            "parents": {k: v[0] for k, v in CUSTOM_DAGS_V3["sme_credit_18"].items()},
            "descriptions": {k: v[1] for k, v in CUSTOM_DAGS_V3["sme_credit_18"].items()},
        },
        "smartgrid_fault_18": {
            "parents": {k: v[0] for k, v in CUSTOM_DAGS_V3["smartgrid_fault_18"].items()},
            "descriptions": {k: v[1] for k, v in CUSTOM_DAGS_V3["smartgrid_fault_18"].items()},
        },
        "obfuscated_child_v3": {k: {"code": v[0], "desc": v[1]} for k, v in OBFUSCATED_CHILD_V3.items()},
        "std_descriptions": STD_DESCRIPTIONS,
    }
    (DATA_DIR / "networks" / "v3_domain_dags.json").write_text(
        json.dumps(dag_export, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    priors: Dict[str, Dict[str, List[str]]] = (
        json.loads(PRIOR_INDEX.read_text(encoding="utf-8")) if PRIOR_INDEX.exists() else {}
    )

    # 1. Standard 3 networks (ALL 45 multi-parent targets, MB prompt!)
    for net in ("child", "alarm", "insurance"):
        parents = parse_bif(DATA_DIR / "networks" / f"{net}.bif")
        targets = [t for t in sorted(parents) if len(parents.get(t, [])) >= 2]
        priors.setdefault(net, {})
        print(f"=== Querying MB Priors: {net.upper()} ({len(targets)} targets) ===", flush=True)
        for t in targets:
            if t in priors[net]:
                continue
            cons, _ = query_deepseek_mb_auditable(key, STD_DESCRIPTIONS[net], t, AUDIT_LOG, benchmark_tag=f"std_{net}", n_repeats=1)
            priors[net][t] = cons
            PRIOR_INDEX.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [{net}] {t}: {cons}", flush=True)

    # 2. Obfuscated CHILD V3 (using ACTUAL X01..X20 codes in prompt & logged verbatim! 3 repeats to verify determinism!)
    orig_to_code = {k: v[0] for k, v in OBFUSCATED_CHILD_V3.items()}
    code_to_orig = {v[0]: k for k, v in OBFUSCATED_CHILD_V3.items()}
    code_descs = {v[0]: v[1] for v in OBFUSCATED_CHILD_V3.values()}
    child_pars = parse_bif(DATA_DIR / "networks" / "child.bif")
    child_tgs = [t for t in sorted(child_pars) if len(child_pars.get(t, [])) >= 2]
    priors.setdefault("obfuscated_child_v3", {})
    print(f"=== Querying Obfuscated CHILD X01..X20 (3 repeats each, verbatim logged) ===", flush=True)
    for t_orig in child_tgs:
        if t_orig in priors["obfuscated_child_v3"]:
            continue
        t_code = orig_to_code[t_orig]
        cons_codes, rec = query_deepseek_mb_auditable(key, code_descs, t_code, AUDIT_LOG, benchmark_tag="obfuscated_child_v3", n_repeats=3)
        cons_orig = sorted(code_to_orig[c] for c in cons_codes if c in code_to_orig)
        priors["obfuscated_child_v3"][t_orig] = cons_orig
        PRIOR_INDEX.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [obf] {t_orig}({t_code}) -> codes={cons_codes} -> orig={cons_orig}", flush=True)

    # 3. ALL multi-parent targets across 3 Zero-Leakage 18-Node Domain DAGs (33+ targets, ZERO drops!)
    for dkey, dspec in CUSTOM_DAGS_V3.items():
        pars = {k: v[0] for k, v in dspec.items()}
        descs = {k: v[1] for k, v in dspec.items()}
        targets = [t for t in sorted(pars) if len(pars.get(t, [])) >= 2]
        priors.setdefault(dkey, {})
        print(f"=== Querying Custom DAG: {dkey} ({len(targets)} ALL multi-parent targets) ===", flush=True)
        for t in targets:
            if t in priors[dkey]:
                continue
            cons, _ = query_deepseek_mb_auditable(key, descs, t, AUDIT_LOG, benchmark_tag=dkey, n_repeats=1)
            priors[dkey][t] = cons
            PRIOR_INDEX.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [{dkey}] {t}: {cons}", flush=True)

    # 4. Forward Clinical Real Datasets (3 repeats each, neutral dictionary defs!)
    priors.setdefault("real_clinical", {})
    print("=== Querying Forward Real Clinical Datasets (3 repeats each, neutral defs) ===", flush=True)
    for rkey, (t_name, rdescs) in REAL_CLINICAL_DESCS.items():
        if rkey in priors["real_clinical"]:
            continue
        cons, _ = query_deepseek_mb_auditable(key, rdescs, t_name, AUDIT_LOG, benchmark_tag=f"real_{rkey}", n_repeats=3)
        priors["real_clinical"][rkey] = cons
        PRIOR_INDEX.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [real] {rkey} -> {cons}", flush=True)

    print(f"\nCompleted ALL auditable MB priors!\n  Index: {PRIOR_INDEX}\n  Raw Audit Log: {AUDIT_LOG}", flush=True)


if __name__ == "__main__":
    main()
