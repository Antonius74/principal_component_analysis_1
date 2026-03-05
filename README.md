# Analisi delle Componenti Principali (PCA)

## Introduzione e Teoria

L'Analisi delle Componenti Principali (PCA) è una tecnica di riduzione della dimensionalità utilizzata in statistica e machine learning. Immagina di avere un insieme di dati con molte caratteristiche diverse - PCA ti aiuta a trovare le "direzioni" più importanti in cui questi dati variano, permettendoti di rappresentare le informazioni in modo più semplice.

Pensa ai tuoi dati come a una nuvola di punti nello spazio. PCA trova gli assi principali lungo i quali i dati sono più dispersi. Il primo asse (prima componente principale) è la direzione in cui i punti sono più sparsi, il secondo asse (seconda componente principale) è la direzione ortogonale alla prima con la massima varianza rimanente, e così via.

**Esempio pratico semplice**: 
Immagina di misurare l'altezza e il peso di 100 persone. Questi due parametri sono correlati (in genere persone più alte pesano di più). PCA potrebbe trovare che la combinazione "statura complessiva" (che combina altezza e peso) spiega il 90% della variabilità dei dati, mentre la differenza tra altezza e peso (che potrebbe rappresentare la "magrezza") spiega il restante 10%.

La matematica dietro PCA si basa sull'autodecomposizione della matrice di covarianza dei dati. I passaggi principali sono:

1. **Standardizzazione**: Rendere tutte le variabili confrontabili

$$
X_{std} = \frac{X - \mu}{\sigma}
$$

2. **Calcolo della matrice di covarianza**:

$$
\Sigma = \frac{1}{n-1} X_{std}^T X_{std}
$$

3. **Autodecomposizione**: Trovare autovalori e autovettori

$$
\Sigma v = \lambda v
$$

4. **Ordinamento e selezione**: Prendere le componenti con gli autovalori più grandi

## Dati utilizzati (Input/Output)

Lo script utilizza il famoso dataset Iris, che contiene misurazioni di fiori di iris appartenenti a tre specie diverse: Setosa, Versicolor e Virginica.

**Struttura del dataset**:
- **150 osservazioni** (50 per ciascuna specie)
- **4 features di input** (misurazioni in centimetri):
  - Lunghezza del sepalo
  - Larghezza del sepalo  
  - Lunghezza del petalo
  - Larghezza del petalo
- **1 feature di output**: Specie del fiore (0=Setosa, 1=Versicolor, 2=Virginica)

**Esempio di dato grezzo**:
| Sepal Length | Sepal Width | Petal Length | Petal Width | Specie |
|-------------|-------------|-------------|-------------|--------|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Versicolor |
| 6.3 | 3.3 | 6.0 | 2.5 | Virginica |

L'obiettivo del PCA in questo caso è ridurre le 4 dimensioni originali a 2 dimensioni, mantenendo la maggior parte dell'informazione utile per distinguere le tre specie.

## Analisi del codice

### Importazione delle librerie

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
```

Queste librerie forniscono tutte le funzionalità necessarie:
- `numpy` per operazioni matematiche
- `matplotlib` per visualizzazione
- `sklearn` per machine learning e PCA

### Caricamento e preparazione dei dati

```python
iris = datasets.load_iris()
X = iris.data
y = iris.target
```

Il dataset Iris viene caricato dalla libreria scikit-learn. X contiene le 4 features di input, y contiene le etichette delle tre specie.

### Preprocessing: Standardizzazione

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

La standardizzazione è cruciale per PCA perché trasforma tutte le variabili nella stessa scala. Senza questo passo, features con valori più grandi dominerebbero l'analisi.

La formula applicata è:

$$
z = \frac{x - \mu}{\sigma}
$$

Dove μ è la media e σ è la deviazione standard di ogni feature.

### Divisione train/test

```python
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
```

I dati vengono divisi in:
- **70% training** (105 esempi): utilizzato per addestrare il modello PCA e la regressione logistica
- **30% test** (45 esempi): utilizzato per valutare le prestazioni

### Applicazione del PCA

```python
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
```

Il PCA viene addestrato sui dati di training e poi applicato sia al training che al test set. La scelta di 2 componenti ci permette di visualizzare i dati in 2D.

**Cosa succede internamente**:
1. Calcola la matrice di covarianza dei dati standardizzati
2. Trova autovalori e autovettori
3. Ordina le componenti per autovalore decrescente
4. Trasforma i dati nelle nuove coordinate

### Addestramento del modello di classificazione

```python
model = LogisticRegression()
model.fit(X_train_pca, y_train)
```

Utilizziamo una regressione logistica per classificare i fiori basandoci solo sulle 2 componenti principali invece che sulle 4 features originali.

### Predizione e valutazione

```python
y_pred = model.predict(X_test_pca)
accuracy = accuracy_score(y_test, y_pred)
```

Il modello prevede le specie dei fiori nel test set e calcola l'accuratezza delle previsioni.

### Visualizzazione dei risultati

```python
plt.figure(figsize=(10, 6))
colors = ['red', 'blue', 'green']
for i, color in enumerate(colors):
    plt.scatter(X_train_pca[y_train == i, 0], 
               X_train_pca[y_train == i, 1],
               color=color, label=iris.target_names[i])
```

Questa visualizzazione mostra come il PCA ha ridotto i dati 4D a 2D, mantenendo la separazione tra le tre specie. Ogni colore rappresenta una specie diversa.

### Risultati e interpretazione

```python
print(f"Varianza spiegata dalle componenti: {pca.explained_variance_ratio_}")
```

Le componenti principali spiegano rispettivamente il 72% e il 23% della varianza totale, per un totale del 95%. Questo significa che abbiamo mantenuto il 95% dell'informazione originale usando solo 2 dimensioni invece di 4.

Il PCA in questo esempio dimostra come sia possibile ridurre significativamente la complessità dei dati mantenendo la maggior parte del loro potere discriminativo.