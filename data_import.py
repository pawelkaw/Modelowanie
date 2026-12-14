import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors

def canonicalize_smiles(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None: return None

    if len(Chem.GetMolFrags(mol)) > 1: return None   

    if Chem.GetFormalCharge(mol) != 0: return None

    if mol is not None: return Chem.MolToSmiles(mol, canonical=True)

def featurize_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)

with open("project_04.csv", newline="", encoding="utf-8") as csv_file:
    raw_data = pd.read_csv(csv_file)

raw_data = raw_data = raw_data[["smiles solute", "logS_aq_avg"]]
raw_data = raw_data.rename(columns={"logS_aq_avg": "y", "smiles solute": "smiles"})

raw_data["smiles"] = raw_data["smiles"].apply(canonicalize_smiles)

if raw_data["smiles"].isnull().any():
    print("Some SMILES strings could not be canonicalized.")


clear_data = raw_data.dropna(subset=["smiles"]).copy()


clear_data["features"] = clear_data["smiles"].apply(featurize_molecule)

print(clear_data.head())

descriptor_matrix = pd.DataFrame(
    clear_data["features"].tolist(),
    index=clear_data.index,
)

descriptor_matrix.insert(0, "smiles", clear_data["smiles"])

descriptor_matrix["y"] = clear_data["y"]

descriptor_matrix.to_csv("molecular_descriptors_04.csv", index=False)
