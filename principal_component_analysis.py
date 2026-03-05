from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Caricamento del dataset sul cancro al seno
cancer_data = load_breast_cancer()
X = cancer_data.data
y = cancer_data.target

# Divisione in train e test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Preprocessing: scaling dei dati
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Applicazione PCA
pca = PCA()
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Analisi della varianza spiegata
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

# Trovare numero di componenti per il 95% di varianza
n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1

# Plot della varianza spiegata
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.bar(range(1, len(explained_variance)+1), explained_variance, alpha=0.5, label='Varianza individuale')
plt.step(range(1, len(cumulative_variance)+1), cumulative_variance, where='mid', label='Varianza cumulativa')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% di varianza')
plt.axvline(x=n_components_95, color='g', linestyle='--', label=f'{n_components_95} componenti')
plt.xlabel('Numero di Componenti Principali')
plt.ylabel('Varianza Spiegata')
plt.title('Varianza Spiegata dalle Componenti Principali')
plt.legend()

# Plot delle prime due componenti principali
plt.subplot(1, 2, 2)
scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis', alpha=0.7)
plt.colorbar(scatter, label='Classe')
plt.xlabel('Prima Componente Principale')
plt.ylabel('Seconda Componente Principale')
plt.title('Prime Due Componenti Principali')
plt.tight_layout()
plt.show()

# PCA con numero ottimale di componenti
pca_optimal = PCA(n_components=n_components_95)
X_train_optimal = pca_optimal.fit_transform(X_train_scaled)
X_test_optimal = pca_optimal.transform(X_test_scaled)

# Addestramento modello logistico con PCA ottimale
lr_model_pca = LogisticRegression(max_iter=1000, random_state=42)
lr_model_pca.fit(X_train_optimal, y_train)
y_pred_pca = lr_model_pca.predict(X_test_optimal)

# Addestramento modello logistico senza PCA per confronto
lr_model_baseline = LogisticRegression(max_iter=1000, random_state=42)
lr_model_baseline.fit(X_train_scaled, y_train)
y_pred_baseline = lr_model_baseline.predict(X_test_scaled)

# Calcolo metriche di valutazione
accuracy_pca = accuracy_score(y_test, y_pred_pca)
accuracy_baseline = accuracy_score(y_test, y_pred_baseline)

print("=== RISULTATI PCA ===")
print(f"Numero ottimale di componenti: {n_components_95}")
print(f"Varianza totale spiegata: {cumulative_variance[n_components_95-1]:.3f}")
print(f"\nAccuracy con PCA: {accuracy_pca:.4f}")
print(f"Accuracy senza PCA: {accuracy_baseline:.4f}")
print(f"Differenza: {accuracy_pca - accuracy_baseline:.4f}")

print("\n=== REPORT DETTAGLIATO CON PCA ===")
print(classification_report(y_test, y_pred_pca, target_names=cancer_data.target_names))

print("\n=== REPORT DETTAGLIATO SENZA PCA ===")
print(classification_report(y_test, y_pred_baseline, target_names=cancer_data.target_names))

# Analisi dei loadings delle componenti principali
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

# Creazione dataframe per analisi loadings
loadings_df = pd.DataFrame(loadings[:, :2], 
                          columns=['PC1', 'PC2'],
                          index=cancer_data.feature_names)

print("\n=== CARICAMENTI DELLE PRIME DUE COMPONENTI ===")
print("Caricamenti più importanti per PC1:")
print(loadings_df['PC1'].abs().sort_values(ascending=False).head(5))

print("\nCaricamenti più importanti per PC2:")
print(loadings_df['PC2'].abs().sort_values(ascending=False).head(5))

# Riduzione dimensionale estrema (2 componenti) per visualizzazione
pca_2d = PCA(n_components=2)
X_train_2d = pca_2d.fit_transform(X_train_scaled)
X_test_2d = pca_2d.transform(X_test_scaled)

# Modello logistico con sole 2 componenti
lr_model_2d = LogisticRegression(max_iter=1000, random_state=42)
lr_model_2d.fit(X_train_2d, y_train)
y_pred_2d = lr_model_2d.predict(X_test_2d)
accuracy_2d = accuracy_score(y_test, y_pred_2d)

print(f"\n=== RISULTATI CON SOLO 2 COMPONENTI ===")
print(f"Accuracy con 2 componenti: {accuracy_2d:.4f}")
print(f"Varianza spiegata: {pca_2d.explained_variance_ratio_.sum():.3f}")

# Confronto finale delle performance
results_comparison = pd.DataFrame({
    'Modello': ['Senza PCA', 'PCA (2 componenti)', f'PCA ({n_components_95} componenti)'],
    'Accuracy': [accuracy_baseline, accuracy_2d, accuracy_pca],
    'Numero Feature': [X.shape[1], 2, n_components_95],
    'Varianza Spiegata': [1.0, pca_2d.explained_variance_ratio_.sum(), cumulative_variance[n_components_95-1]]
})

print("\n=== CONFRONTO FINALE DEI MODELLI ===")
print(results_comparison)