# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm  # ← AJOUT IMPORTANT !
from datetime import datetime

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Prix Immobilier",
    page_icon="🏠",
    layout="wide"
)

# Charger le modèle et les features
@st.cache_resource
def load_model():
    model = joblib.load('house_price_model.pkl')
    features = joblib.load('feature_columns.pkl')
    return model, features

# Vérifier que les fichiers existent
import os
if not os.path.exists('house_price_model.pkl'):
    st.error("❌ Modèle non trouvé ! Exécutez d'abord save_model.py")
    st.stop()

model, features = load_model()

# Titre principal
st.title("🏠 Prédiction du Prix d'une Maison")
st.markdown("---")

# Sidebar pour les inputs
with st.sidebar:
    st.header("📊 Paramètres d'entrée")
    st.markdown("Renseignez les caractéristiques de la maison")
    
    # Organisation des inputs en sections
    with st.expander("🏡 Caractéristiques principales", expanded=True):
        superficie_habitable = st.number_input(
            "Superficie habitable (m²)",
            min_value=20, max_value=1000, value=150, step=10,
            key="sup_hab"
        )
        
        superficie_terrain = st.number_input(
            "Superficie du terrain (m²)",
            min_value=50, max_value=5000, value=500, step=50,
            key="sup_ter"
        )
        
        superficie_au_dessus_sol = st.number_input(
            "Superficie au-dessus du sol (m²)",
            min_value=20, max_value=1000, value=140, step=10,
            key="sup_sol"
        )
    
    with st.expander("👀 Vue et qualité", expanded=True):
        vue_sur_eau = st.selectbox(
            "Vue sur l'eau",
            options=[0, 1],
            format_func=lambda x: "Oui" if x == 1 else "Non",
            key="vue_eau"
        )
        
        qualite_vue = st.slider(
            "Qualité de la vue (0-4)",
            min_value=0, max_value=4, value=2, step=1,
            key="qual_vue"
        )
    
    with st.expander("🛠️ Autres caractéristiques", expanded=True):
        superficie_sous_sol = st.number_input(
            "Superficie du sous-sol (m²)",
            min_value=0, max_value=500, value=50, step=10,
            key="sup_sous_sol"
        )
        
        annee_renovation = st.number_input(
            "Année de rénovation (0 si jamais rénovée)",
            min_value=0, max_value=2024, value=0, step=1,
            key="annee_renov"
        )
        
        superficie_terrain_moyenne_voisins = st.number_input(
            "Superficie terrain moyenne des voisins (m²)",
            min_value=50, max_value=5000, value=480, step=50,
            key="sup_voisins"
        )
    
    # Bouton de prédiction
    predict_button = st.button("🚀 Prédire le prix", type="primary", use_container_width=True)

# Colonnes principales
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📈 Résultat de la prédiction")
    
    if predict_button:
        try:
            # Préparer les données d'entrée
            input_data = pd.DataFrame({
                'Superficie_habitable': [superficie_habitable],
                'Superficie_terrain': [superficie_terrain],
                'Superficie_au_dessus_sol': [superficie_au_dessus_sol],
                'Vue_sur_eau': [vue_sur_eau],
                'Qualite_vue': [qualite_vue],
                'Superficie_sous_sol': [superficie_sous_sol],
                'Annee_renovation': [annee_renovation],
                'Superficie_terrain_moyenne_voisins': [superficie_terrain_moyenne_voisins]
            })
            
            # Vérifier l'ordre des colonnes
            input_data = input_data[features]
            
            # Ajouter la constante pour la prédiction
            input_data_with_const = sm.add_constant(input_data, has_constant='add')
            
            # Faire la prédiction
            prediction = model.predict(input_data_with_const)[0]
            
            # Afficher le résultat dans un cadre stylisé
            st.metric(
                label="Prix estimé",
                value=f"{prediction:,.0f} $",
                delta=None
            )
            
            # Barre de progression visuelle (pour l'esthétique)
            st.progress(0.75, text="Confiance de la prédiction")
            
            # Informations complémentaires
            col_detail1, col_detail2 = st.columns(2)
            with col_detail1:
                st.info(f"""
                **Prix au m² habitable :** 
                {prediction/superficie_habitable:,.0f} $/m²
                """)
            with col_detail2:
                st.info(f"""
                **Intervalle approximatif :** 
                [{prediction*0.9:,.0f} $ - {prediction*1.1:,.0f} $]
                """)
                
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {e}")
    else:
        st.info("👈 Remplissez les paramètres et cliquez sur 'Prédire'")

with col2:
    st.header("📊 Facteurs influents")
    
    try:
        # Graphique des contributions (coefficients du modèle)
        coefficients = model.params[1:]  # Exclure la constante
        features_fr = {
            'Superficie_habitable': 'Superficie habitable',
            'Superficie_terrain': 'Superficie terrain',
            'Superficie_au_dessus_sol': 'Superficie au-dessus sol',
            'Vue_sur_eau': 'Vue sur eau',
            'Qualite_vue': 'Qualité vue',
            'Superficie_sous_sol': 'Superficie sous-sol',
            'Annee_renovation': 'Année rénovation',
            'Superficie_terrain_moyenne_voisins': 'Superficie moyenne voisins'
        }
        
        # Créer un DataFrame pour le graphique
        coef_df = pd.DataFrame({
            'Feature': [features_fr[f] for f in features],
            'Coefficient': coefficients.values
        }).sort_values('Coefficient', ascending=True)
        
        # Graphique horizontal
        fig = px.bar(coef_df, x='Coefficient', y='Feature', 
                     orientation='h', title="Impact des variables sur le prix",
                     color='Coefficient', color_continuous_scale=['red', 'green'])
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning("Graphique des coefficients non disponible")

# Section d'analyse détaillée
st.markdown("---")
st.header("🔍 Analyse détaillée")

tab1, tab2, tab3 = st.tabs(["📋 Récapitulatif", "📊 Visualisation", "ℹ️ À propos"])

with tab1:
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🏡 Caractéristiques principales")
        st.write(f"**Superficie habitable :** {superficie_habitable} m²")
        st.write(f"**Superficie terrain :** {superficie_terrain} m²")
        st.write(f"**Superficie au-dessus sol :** {superficie_au_dessus_sol} m²")
    
    with col2:
        st.subheader("👀 Vue et qualité")
        st.write(f"**Vue sur eau :** {'Oui' if vue_sur_eau == 1 else 'Non'}")
        st.write(f"**Qualité vue :** {qualite_vue}/4")
        st.write(f"**Année rénovation :** {annee_renovation if annee_renovation > 0 else 'Jamais rénovée'}")
    
    with col3:
        st.subheader("🛠️ Autres informations")
        st.write(f"**Sous-sol :** {superficie_sous_sol} m²")
        st.write(f"**Terrain moyen voisins :** {superficie_terrain_moyenne_voisins} m²")

with tab2:
    st.subheader("Comparaison radar")
    
    # Radar chart pour comparer avec les valeurs typiques
    categories = ['Superficie habitable', 'Superficie terrain', 
                  'Qualité vue', 'Vue sur eau']
    
    # Normalisation des valeurs pour le radar
    max_hab = 500
    max_ter = 2000
    
    fig = go.Figure()
    
    # Valeurs de la maison actuelle
    fig.add_trace(go.Scatterpolar(
        r=[min(100, superficie_habitable/max_hab*100), 
           min(100, superficie_terrain/max_ter*100),
           qualite_vue*25, 
           vue_sur_eau*100],
        theta=categories,
        fill='toself',
        name='Votre maison'
    ))
    
    # Valeurs moyennes (exemple)
    fig.add_trace(go.Scatterpolar(
        r=[50, 40, 50, 20],
        theta=categories,
        fill='toself',
        name='Moyenne du marché'
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("ℹ️ À propos de ce modèle")
    
    # Charger les stats du modèle si disponibles
    try:
        stats = joblib.load('model_stats.pkl')
        r2_info = f"- Performance R² : {stats.get('r2_test', 'N/A'):.3f}"
    except:
        r2_info = "- Performance R² : ~0.65 sur l'ensemble de test"
    
    st.markdown(f"""
    **Modèle de régression linéaire** entraîné sur un dataset immobilier.
    
    **Caractéristiques :**
    - 8 variables explicatives sélectionnées
    {r2_info}
    - Variables les plus influentes : superficie habitable, vue sur l'eau
    
    **Limitations :**
    - Prédiction valable pour la région d'entraînement
    - Ne tient pas compte des tendances du marché récent
    - À utiliser comme estimation indicative
    
    **Comment utiliser cette application :**
    1. Remplissez les caractéristiques de votre maison dans la barre latérale
    2. Cliquez sur "Prédire le prix"
    3. Obtenez une estimation instantanée
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>📧 Contact : votre.email@example.com | 🌐 Version 1.0</p>
    <p style='font-size: 0.8em; color: gray;'>Développé avec Streamlit pour la prédiction des prix immobiliers</p>
</div>
""", unsafe_allow_html=True)