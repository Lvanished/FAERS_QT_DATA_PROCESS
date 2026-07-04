"""
============================================================================
Drug Name Normalization, Classification & Filtering
============================================================================
- Salt/ester/hydrate stripping
- Combination drug detection
- Biologic, vaccine, contrast, electrolyte, nutrition, rescue drug flagging
- Small-molecule filtering by SMILES
- Ambiguous name detection
- Antiarrhythmic & confounded drug identification

Used by: build_qt_training_dataset.py
============================================================================
"""
import re
from typing import Optional

# ============================================================================
# Salt / Ester / Hydrate / Counter-ion Suffixes
# ============================================================================
SALT_SUFFIXES = sorted([
    "DIHYDROCHLORIDE", "HYDROCHLORIDE", "HYDROBROMIDE",
    "MONOHYDROCHLORIDE", "TRIHYDROCHLORIDE",
    "DIETHANOLAMINE", "TROMETHAMINE", "TROMETAMOL", "MEGLUMINE", "BENZATHINE",
    "ETHANOLAMINE", "DIETHYLAMINE", "PIPERAZINE", "CHOLINE",
    "LYSINE", "ARGININE", "HISTIDINE", "GLYCINE", "ALANINE",
    "SUCCINATE", "FUMARATE", "MALEATE", "TARTRATE", "CITRATE",
    "MESYLATE", "BESYLATE", "BESILATE", "TOSYLATE", "NAPSYLATE",
    "ACETATE", "PROPIONATE", "BUTYRATE", "VALERATE",
    "PHOSPHATE", "DIPHOSPHATE", "LACTATE", "MALATE", "OXALATE",
    "GLUCONATE", "CARBONATE", "BICARBONATE", "NITRATE",
    "BROMIDE", "CHLORIDE", "IODIDE", "FLUORIDE",
    "SULFATE", "BISULFATE", "SULPHATE",
    "SODIUM", "POTASSIUM", "CALCIUM", "MAGNESIUM", "ZINC", "IRON",
    "PAMOATE", "EMBONATE", "XINAFOATE", "CAMSYLATE",
    "EDISYLATE", "ESYLATE", "ISETHIONATE",
    "PALMITATE", "STEARATE", "SALICYLATE", "TANNATE", "TEOCLATE",
    "TRIETHIODIDE", "UNDECYLENATE",
    "LAURYL SULFATE", "METHYL SULFATE",
    "DIHYDRATE", "TRIHYDRATE", "MONOHYDRATE", "HEMIHYDRATE",
    "HYDRATE", "ANHYDROUS", "ANHYDROUS",
    "POLISTIREX", "RESIN", "OLEATE",
], key=len, reverse=True)

# ============================================================================
# Combination Drug Indicators
# ============================================================================
COMBINATION_PATTERNS = [
    r"\s*;\s*",
    r"\s*/\s*",
    r"\s*\\\s*",
    r"\s+AND\s+",
    r"\s*&\s*",
    r"\s*\+\s*",
    r"\s+PLUS\s+",
    r"\s+WITH\s+",
    r"\bMULTI.INGREDIENT\b",
    r"\bCOMBINATION\b",
    r"\bCOMPOUND\b",
    r"\bMIXTURE\b",
    r"\bFORMULA\b",
]

# ============================================================================
# Category Detection Patterns
# ============================================================================

BIOLOGIC_PATTERNS = [
    r"-MAB\b", r"-XIMAB\b", r"-ZUMAB\b", r"-UMAB\b", r"-OMAB\b",
    r"-CEPT\b", r"\bVACCINE\b", r"\bTOXOID\b", r"\bANTITOXIN\b",
    r"\bIMMUNOGLOBULIN\b", r"\bIGG\b", r"\bIGA\b", r"\bIGE\b",
    r"\bINTERFERON\b", r"\bPEGINTERFERON\b", r"\bPEGFILGRASTIM\b",
    r"\bFILGRASTIM\b", r"\bEPOETIN\b", r"\bDARBEPOETIN\b",
    r"\bINSULIN\b(?!\s*(GLARGINE|DETEMIR|DEGLUDEC|ASPART|LISPRO|GLULISINE|HUMAN|PORK|BEEF|ISOPHANE))",
    r"\bGLUCAGON\b", r"\bSOMATROPIN\b", r"\bFOLLITROPIN\b",
    r"\bCHORIOGONADOTROPIN\b", r"\bTHYROTROPIN\b", r"\bCORTICOTROPIN\b",
    r"\bBOTULINUM\b", r"\bHYALURONIDASE\b", r"\bCOLLAGENASE\b",
    r"\bALTEPLASE\b", r"\bRETEPLASE\b", r"\bTENECTEPLASE\b",
    r"\bUROKINASE\b", r"\bSTREPTOKINASE\b",
    r"\bHEPARIN\b", r"\bENOXAPARIN\b", r"\bDALTEPARIN\b",
    r"\bTINZAPARIN\b", r"\bFONDAPARINUX\b",
    r"\bPLASMA\b", r"\bALBUMIN\b", r"\bPROTEIN\b",
    r"\bPEPTIDE\b", r"\bVENOM\b", r"\bANTIVENIN\b",
    r"\bSERUM\b", r"\bBLOOD\b", r"\bCELLS?\b",
    r"\bVIRUS\b", r"\bVIRAL\b", r"\bLIVE\b", r"\bATTENUATED\b",
    r"\bRECOMBINANT\b", r"\bANTISENSE\b", r"\bSIRNA\b",
    r"\bOLIGONUCLEOTIDE\b", r"\bGENE\s+THERAPY\b",
    r"\bMONOCLONAL\b", r"\bPOLYCLONAL\b",
    r"\bANTIBODY\b", r"\bFAB\b", r"\bFC\s+FUSION\b",
]

VACCINE_PATTERNS = [
    r"\bVACCINE\b", r"\bTOXOID\b", r"\bIMMUNIZATION\b",
    r"\bVACCIN\b", r"\bCONJUGATE\s+VACCINE\b",
    r"\bPOLYSACCHARIDE\s+VACCINE\b", r"\bRECOMBINANT\s+VACCINE\b",
    r"\bINACTIVATED\b", r"\bLIVE\s+ATTENUATED\b",
    r"\bVIRUS\s+(LIKE|VLP)\b",
]

CONTRAST_PATTERNS = [
    r"\bCONTRAST\b", r"\bGADOLINIUM\b", r"\bGADOPENTETATE\b",
    r"\bGADOBUTROL\b", r"\bGADOTERATE\b", r"\bGADOXETATE\b",
    r"\bIOHEXOL\b", r"\bIOPAMIDOL\b", r"\bIODIXANOL\b",
    r"\bIOVERSOL\b", r"\bIOPROMIDE\b", r"\bIOMEPROL\b",
    r"\bDIATRIZOATE\b", r"\bIOXAGLATE\b", r"\bIOTHALAMATE\b",
    r"\bBARIUM\b", r"\bTECHNETIUM\b", r"\bTC-99M\b",
    r"\bRADIOPHARMACEUTICAL\b", r"\bRADIOACTIVE\b",
    r"\bFLUORESCEIN\b", r"\bINDOCYANINE\b",
]

ELECTROLYTE_SUPPLEMENT_PATTERNS = [
    r"\bPOTASSIUM\s+CHLORIDE\b", r"\bPOTASSIUM\s+CITRATE\b",
    r"\bPOTASSIUM\s+PHOSPHATE\b", r"\bPOTASSIUM\s+ACETATE\b",
    r"\bPOTASSIUM\s+BICARBONATE\b", r"\bMAGNESIUM\s+SULFATE\b",
    r"\bMAGNESIUM\s+CHLORIDE\b", r"\bMAGNESIUM\s+OXIDE\b",
    r"\bMAGNESIUM\s+CITRATE\b", r"\bMAGNESIUM\s+GLUCONATE\b",
    r"\bCALCIUM\s+CHLORIDE\b", r"\bCALCIUM\s+GLUCONATE\b",
    r"\bCALCIUM\s+CARBONATE\b", r"\bCALCIUM\s+ACETATE\b",
    r"\bSODIUM\s+CHLORIDE\b", r"\bSODIUM\s+BICARBONATE\b",
    r"\bSODIUM\s+PHOSPHATE\b",
    r"\bELECTROLYTE\b", r"\bORAL\s+REHYDRATION\b",
]

NUTRITION_PATTERNS = [
    r"\bVITAMIN\b", r"\bMULTIVITAMIN\b", r"\bMINERAL\b",
    r"\bAMINO\s+ACID\b", r"\bFATTY\s+ACID\b", r"\bOMEGA-3\b",
    r"\bTRACE\s+ELEMENT\b", r"\bNUTRITION\b", r"\bNUTRITIONAL\b",
    r"\bDIETARY\b", r"\bENTERAL\b", r"\bPARENTERAL\s+NUTRITION\b",
    r"\bTOTAL\s+PARENTERAL\b", r"\bTPN\b",
    r"\bIRON\s+(SUCROSE|DEXTRAN|ISOMALTOSIDE|CARBOXYMALTOSE|FERRIC|FERROUS|FERUMOXYTOL)\b",
    r"\bFERROUS\b", r"\bFERRIC\b",
    r"\bFOLIC\s+ACID\b", r"\bFOLATE\b", r"\bASCORBIC\s+ACID\b",
    r"\bTHIAMINE\b", r"\bRIBOFLAVIN\b", r"\bPYRIDOXINE\b",
    r"\bCYANOCOBALAMIN\b", r"\bHYDROXOCOBALAMIN\b",
    r"\bCHOLECALCIFEROL\b", r"\bERGOCALCIFEROL\b",
    r"\bPHYTOMENADIONE\b", r"\bPHYTONADIONE\b",
    r"\bRETINOL\b", r"\bTOCOPHEROL\b", r"\bBIOTIN\b",
    r"\bZINC\s+(SULFATE|GLUCONATE|ACETATE|OXIDE)\b",
    r"\bSELENIUM\b", r"\bCHROMIUM\b", r"\bCOPPER\b",
    r"\bGLUCOSE\b", r"\bDEXTROSE\b", r"\bSUCROSE\b",
    r"\bLACTATED\s+RINGER\b", r"\bRINGER\b",
]

RESCUE_EMERGENCY_PATTERNS = [
    r"\bEPINEPHRINE\b", r"\bADRENALINE\b", r"\bNOREPINEPHRINE\b",
    r"\bNORADRENALINE\b", r"\bDOPAMINE\b", r"\bDOBUTAMINE\b",
    r"\bATROPINE\b", r"\bNALOXONE\b", r"\bNALTREXONE\b",
    r"\bFLUMAZENIL\b", r"\bGLUCAGON\b",
    r"\bSODIUM\s+BICARBONATE\b",
    r"\bLIDOCAINE\b(?!\s*(HYDROCHLORIDE|PATCH|CREAM|OINTMENT|GEL|SPRAY))",
    r"\bAMIODARONE\b", r"\bADENOSINE\b",
    r"\bVASOPRESSIN\b", r"\bDOBUTAMINE\b",
    r"\bISOPROTERENOL\b", r"\bISOPRENALINE\b",
    r"\bPHENYLEPHRINE\b", r"\bEPHEDRINE\b",
]

# ============================================================================
# Known Drug Sets
# ============================================================================

ANTIARRHYTHMIC_DRUGS = {
    "AMIODARONE", "SOTALOL", "DOFETILIDE", "IBUTILIDE",
    "FLECAINIDE", "PROPAFENONE", "QUINIDINE", "DISOPYRAMIDE",
    "MEXILETINE", "DRONEDARONE", "VERNAKALANT",
    "PROCAINAMIDE", "BRETYLIUM", "MORICIZINE",
}

ELECTROLYTE_PERTURBING_DRUGS = {
    "FUROSEMIDE", "BUMETANIDE", "TORSEMIDE", "ETHACRYNIC ACID",
    "HYDROCHLOROTHIAZIDE", "CHLORTHALIDONE", "INDAPAMIDE", "METOLAZONE",
    "SPIRONOLACTONE", "EPLERENONE", "AMILORIDE", "TRIAMTERENE",
    "AMPHOTERICIN B", "CISPLATIN", "CARBOPLATIN",
    "MANNITOL", "ACETAZOLAMIDE", "DORZOLAMIDE",
}

# ============================================================================
# Ambiguous Drug Name Patterns (cannot determine active ingredient)
# ============================================================================
AMBIGUOUS_PATTERNS = [
    r"^\s*$", r"^UNKNOWN", r"^NOT\s+SPECIFIED", r"^UNSPECIFIED",
    r"^OTHER\s*$", r"^MISC", r"^MULTIPLE", r"^VARIOUS",
    r"^NO\s+DRUG", r"^NONE\s*$", r"^N/A",
    r"^DRUG\s+NAME\s+UNKNOWN", r"^UNKNOWN\s+DRUG",
    r"^PLACEBO", r"^INVESTIGATIONAL\s+DRUG",
    r"^HERBAL", r"^HOMEOPATHIC", r"^TRADITIONAL\s+CHINESE",
    r"^AYURVEDIC", r"^NATURAL\s+PRODUCT",
    r"^DIETARY\s+SUPPLEMENT", r"^FOOD\s+SUPPLEMENT",
    r"^COUGH\s+SYRUP", r"^COLD\s+REMEDY",
    r"^PAIN\s+KILLER", r"^SLEEP\s+AID",
]


# ============================================================================
# Public API
# ============================================================================

def normalize_drug_name(name: str) -> dict:
    """Normalize a drug active ingredient name."""
    if not isinstance(name, str) or not name.strip():
        return {
            "raw": name, "normalized": "", "is_combination": False,
            "is_salt": False, "parent_drug": "", "salt_suffix": None,
        }

    raw = name.strip()
    upper = raw.upper().strip()
    upper = re.sub(r"\s+", " ", upper)
    # Remove parenthetical content like "(AS HYDROCHLORIDE)"
    upper = re.sub(r"\s*\([^)]*\)\s*", " ", upper).strip()

    # Combination detection
    is_combination = False
    for pat in COMBINATION_PATTERNS:
        if re.search(pat, raw, re.IGNORECASE):
            is_combination = True
            break

    # Salt stripping
    is_salt = False
    salt_suffix = None
    normalized = upper

    for suffix in SALT_SUFFIXES:
        pattern = r"\s+" + re.escape(suffix) + r"$"
        m = re.search(pattern, normalized)
        if m:
            normalized = normalized[:m.start()].strip()
            is_salt = True
            salt_suffix = suffix
            break

    # Extra cleanup
    normalized = normalized.strip().rstrip(",-. ").strip()

    return {
        "raw": raw,
        "normalized": normalized,
        "is_combination": is_combination,
        "is_salt": is_salt,
        "parent_drug": normalized,
        "salt_suffix": salt_suffix,
    }


def is_biologic(name: str) -> bool:
    """Check if name indicates a biologic/large-molecule product."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return False
    for pat in BIOLOGIC_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_vaccine(name: str) -> bool:
    """Check if name indicates a vaccine."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return False
    for pat in VACCINE_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_contrast_agent(name: str) -> bool:
    """Check if name indicates a contrast/imaging agent."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return False
    for pat in CONTRAST_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_electrolyte_supplement(name: str) -> bool:
    """Check if name indicates an electrolyte supplement."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return False
    for pat in ELECTROLYTE_SUPPLEMENT_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_nutritional(name: str) -> bool:
    """Check if name indicates a nutritional supplement."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return False
    for pat in NUTRITION_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_rescue_drug(name: str) -> bool:
    """Check if name indicates a rescue/emergency drug."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return False
    for pat in RESCUE_EMERGENCY_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_ambiguous(name: str) -> bool:
    """Check if drug name is ambiguous / cannot determine active ingredient."""
    upper = name.upper().strip() if isinstance(name, str) else ""
    if not upper:
        return True
    for pat in AMBIGUOUS_PATTERNS:
        if re.search(pat, upper):
            return True
    return False


def is_small_molecule(smiles: str, mw: Optional[float] = None) -> bool:
    """Check if SMILES represents a small molecule."""
    if not smiles or not isinstance(smiles, str) or smiles.strip() == "":
        return False
    s = smiles.strip()
    if len(s) > 500:
        return False
    amide_count = len(re.findall(r"N[Cc](?![a-z])", s))
    if amide_count > 8:
        return False
    if mw is not None:
        try:
            if float(mw) > 2000:
                return False
        except (ValueError, TypeError):
            pass
    if len(s) < 5 and "C" not in s and "c" not in s:
        return False
    return True


def is_electrolyte_perturbing(normalized_name: str) -> bool:
    """Check if drug is a known electrolyte-perturbing agent."""
    return normalized_name.upper().strip() in ELECTROLYTE_PERTURBING_DRUGS


def is_antiarrhythmic(normalized_name: str) -> bool:
    """Check if drug is an antiarrhythmic with reverse-causality concern."""
    return normalized_name.upper().strip() in ANTIARRHYTHMIC_DRUGS


def get_full_exclude_reason(row: dict) -> Optional[str]:
    """
    Comprehensive exclusion reason categorization.
    Returns None if drug should NOT be excluded.
    """
    reasons = []
    if row.get("is_ambiguous"):
        reasons.append("ambiguous_name")
    if row.get("is_biologic"):
        reasons.append("biologic")
    if row.get("is_vaccine"):
        reasons.append("vaccine")
    if row.get("is_contrast"):
        reasons.append("contrast_agent")
    if row.get("is_nutritional"):
        reasons.append("nutritional_supplement")
    if row.get("is_combination"):
        reasons.append("combination_drug")
    if row.get("is_electrolyte_supp"):
        reasons.append("electrolyte_supplement")
    if row.get("is_electrolyte_perturbing"):
        reasons.append("electrolyte_perturbing")
    if row.get("is_antiarrhythmic"):
        reasons.append("antiarrhythmic_confounded")
    if row.get("is_rescue"):
        reasons.append("rescue_emergency_drug")
    if not row.get("has_smiles"):
        reasons.append("no_smiles")
    if row.get("has_smiles") and not row.get("is_small_mol"):
        reasons.append("not_small_molecule")
    return ";".join(reasons) if reasons else None
