import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import Descriptors

from sklearn.model_selection import train_test_split



with open("molecular_descriptors_04.csv", newline="", encoding="utf-8") as csv_file:
    data = pd.read_csv(csv_file)


X = pd.DataFrame(data.drop(columns=["y", "smiles"]))
X = X.replace([np.inf, -np.inf], np.nan)
y = data["y"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2137
)

print("Zbiór uczący:", len(X_train))
print("Zbiór testowy:", len(X_test))


split_assignments = data[["smiles"]].copy()
split_assignments["subset"] = "train"
split_assignments.loc[X_test.index, "subset"] = "test"
split_assignments.to_csv("split.csv", index=False)

print(split_assignments.head())


y_train.hist(bins=25, edgecolor="white")
plt.xlabel("Logarytm rozpuszczalności")
plt.ylabel("Liczba związków")
plt.show()

print(y_train.describe())

# Porównujemy dwie miary wielkości cząsteczki.
size_descriptors = X_train[["HeavyAtomCount", "MolWt"]]
size_descriptors.plot.scatter(x="HeavyAtomCount", y="MolWt", alpha=0.4)
plt.show()

print(size_descriptors.corr().round(3))

# Każdy brak jest liczony jako jeden przy sumowaniu w kolumnie.
missing_counts = X_train.isna().sum()
missing_counts.sort_values(ascending=False).head()

# Usuwamy całą kolumnę, nawet jeśli brakuje tylko jednej wartości.
X_complete = X_train.dropna(axis=1)
print("Usunięto kolumn:", X_train.shape[1] - X_complete.shape[1])
print("Pozostało kolumn:", X_complete.shape[1])

# Dwukropek oznacza wszystkie wiersze. Warunek po przecinku wybiera kolumny.
X_variable = X_complete.loc[:, X_complete.nunique() > 1]
print("Pozostało kolumn:", X_variable.shape[1])


# Średnią i odchylenie obliczamy osobno dla każdej kolumny zbioru uczącego.
train_means = X_variable.mean()
train_stds = X_variable.std()
Z = (X_variable - train_means) / train_stds

# Porównujemy korelację między deskryptorami z ich korelacjami z y.
print("Korelacja między deskryptorami:", size_descriptors["MolWt"].corr(size_descriptors["HeavyAtomCount"]).round(3))
print("Korelacje z y:")
print(size_descriptors.corrwith(y_train).round(3))


# Obliczamy korelacje wszystkich par deskryptorów po standaryzacji.
corr_before_selection = Z.corr()

# Na obu mapach używamy tej samej skali kolorów.
plt.figure(figsize=(7, 6))
plt.imshow(corr_before_selection, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
plt.colorbar(label=r"$r_{ij}$")
plt.title("Korelacje między deskryptorami przed selekcją")
plt.xlabel("Indeks deskryptora j")
plt.ylabel("Indeks deskryptora i")
plt.show()

# Obliczamy bezwzględne korelacje między deskryptorami oraz z y.
abs_descriptor_corr = corr_before_selection.abs()
abs_corr_with_y = Z.corrwith(y_train).abs()

# Zaczynamy od najsilniejszej korelacji z y. Przy remisie liczy się kolejność kolumn.
descriptor_ranking = abs_corr_with_y.sort_values(ascending=False, kind="stable")
selected_descriptors = []

for descriptor in descriptor_ranking.index:
    # Pierwszy deskryptor zachowujemy. Kolejne porównujemy z już wybranymi.
    if not selected_descriptors or abs_descriptor_corr.loc[descriptor, selected_descriptors].max() <= 0.90:
        selected_descriptors.append(descriptor)

Z_filtered = Z[selected_descriptors]
print("Pozostało kolumn:", Z_filtered.shape[1])

# Zachowujemy kolejność RDKit na wykresie, aby ułatwić porównanie map.
corr_after_selection = Z.loc[:, Z.columns.isin(selected_descriptors)].corr()

# Na obu mapach używamy tej samej skali kolorów.
plt.figure(figsize=(7, 6))
plt.imshow(corr_after_selection, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
plt.colorbar(label=r"$r_{ij}$")
plt.title("Korelacje między deskryptorami po selekcji")
plt.xlabel("Indeks deskryptora j")
plt.ylabel("Indeks deskryptora i")
plt.show()

# Sprawdzamy, czy kolejna kolumna zwiększa rząd macierzy.
independent_descriptors = []
for descriptor in Z_filtered:
    Z_candidate = Z_filtered[independent_descriptors + [descriptor]]
    if np.linalg.matrix_rank(Z_candidate) > len(independent_descriptors):
        independent_descriptors.append(descriptor)

Z_independent = Z_filtered[independent_descriptors]
print("Pozostało kolumn:", Z_independent.shape[1])

# Drugi element shape podaje liczbę kolumn na danym etapie.
descriptor_counts = {
    "Przed filtracją": X_train.shape[1],
    "Kolumny bez braków": X_complete.shape[1],
    "Po usunięciu stałych": X_variable.shape[1],
    "Standaryzacja": Z.shape[1],
    "|r| ≤ 0,90": Z_filtered.shape[1],
    "Niezależność liniowa": Z_independent.shape[1],
}

selection_summary = pd.Series(descriptor_counts, name="Liczba deskryptorów")
selection_summary.to_csv("feature_selection.csv", index_label="Etap")
selection_summary.to_frame()

