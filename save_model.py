# save_model.py
import pandas as pd
import numpy as np
import joblib
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

# Charger et préparer les données (comme dans votre analyse)
data = pd.read_csv("Housing.csv", index_col=0)

# Renommage des colonnes
data.columns = [
    "Date_vente", "Prix", "Nombre_chambres", "Nombre_salles_bain",
    "Superficie_habitable", "Superficie_terrain", "Nombre_etages",
    "Vue_sur_eau", "Qualite_vue", "Etat_general", "Qualite_construction",
    "Superficie_au_dessus_sol", "Superficie_sous_sol", "Annee_construction",
    "Annee_renovation", "Code_postal", "Latitude", "Longitude",
    "Superficie_moyenne_voisins", "Superficie_terrain_moyenne_voisins"
]

# Sélection des features (comme dans votre modèle final)
new_selection = ['Superficie_habitable', 'Superficie_terrain', 
                 'Superficie_au_dessus_sol', 'Vue_sur_eau', 
                 'Qualite_vue', 'Superficie_sous_sol', 
                 'Annee_renovation', 'Superficie_terrain_moyenne_voisins']

# Diviser les données
train, test = train_test_split(data, test_size=0.2, random_state=42)

# Préparer X et y
X_train = train[new_selection]
y_train = train["Prix"]
X_test = test[new_selection]
y_test = test["Prix"]

# Entraîner le modèle avec statsmodels (pour avoir les constantes)
X_train_with_const = sm.add_constant(X_train)
model = sm.OLS(y_train, X_train_with_const).fit()

# Sauvegarder le modèle et les colonnes nécessaires
joblib.dump(model, 'house_price_model.pkl')
joblib.dump(new_selection, 'feature_columns.pkl')

print("✅ Modèle sauvegardé avec succès!")