
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ----------------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------------
st.set_page_config(page_title="Dones · Demo", layout="wide")

st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] {
            width: 100px;
            background-color: rgba(255, 255, 255, 0.0);
        }
        .stAppHeader {
            font-size: 10px;
            background-color: rgba(255, 255, 255, 0.0);
            visibility: visible;
        }
        .block-container {
             margin:1rem;
             padding-top: 0rem;
             padding-bottom: 0rem;
             padding-left: 5rem;
             padding-right: 5rem;
        }
        div[data-baseweb="checkbox"] { transform: scale(0.5); }
        h2, h3, h5 { text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.header("👩 Dones (Demo sense base de dades)")

# ----------------------------------------------------------------------------------
# DATA (DEMO MODE)
# ----------------------------------------------------------------------------------
@st.cache_data
def generate_demo_data(n_users:int=1200, n_downloads:int=5000, seed:int=42):
    rng = np.random.default_rng(seed)
    ambits = [
        "Educació i farmàcia","Medi ambient","Ciències socials",
        "Enginyeria i arquitectura","Turisme i serveis",
        "Cultura i comunicació","Administració pública","Salut i benestar"
    ]
    ambit_probs = np.array([0.13,0.12,0.14,0.18,0.12,0.11,0.10,0.10])
    ambit_probs = ambit_probs/ambit_probs.sum()

    generes = ["Mujer","Hombre","Otros","No respondido","No se recoge"]
    genere_probs = np.array([0.53,0.41,0.03,0.02,0.01])

    usuarios = pd.DataFrame({
        "usuario": [f"u{str(i).zfill(4)}" for i in range(n_users)],
        "genero": rng.choice(generes, size=n_users, p=genere_probs),
        "nomambito": rng.choice(ambits, size=n_users, p=ambit_probs)
    })

    # Descargas: ligadas a usuarios; leve sesgo a más descargas por mujeres
    weights = usuarios["genero"].map({"Mujer":1.15, "Hombre":0.95, "Otros":1.0, "No respondido":0.6, "No se recoge":0.6}).fillna(1.0)
    probs = weights/weights.sum()
    sampled_idx = rng.choice(usuarios.index, size=n_downloads, replace=True, p=probs.values)
    descargas = pd.DataFrame({
        "id": np.arange(1, n_downloads+1),
        "usuario": usuarios.loc[sampled_idx, "usuario"].values
    })

    return usuarios, descargas

usuarios, descargas = generate_demo_data()

# ----------------------------------------------------------------------------------
# METRICS (replican la lógica de tu versión SQL)
# ----------------------------------------------------------------------------------
# Agrupar 'No se recoge' y 'No respondido' en 'No especificado'
usuarios_mod = usuarios.copy()
usuarios_mod["genere"] = usuarios_mod["genero"].replace({"No se recoge":"No especificado","No respondido":"No especificado"})

df_grouped = usuarios_mod.groupby("genere", as_index=False).agg(total_usuaris=("genere","size"))
total_usuarios = df_grouped["total_usuaris"].sum()
df_grouped["percentatge"] = (df_grouped["total_usuaris"]/total_usuarios)*100

# Porcentaje mujeres sobre quienes reportaron género
reported_mask = df_grouped["genere"].isin(["Hombre","Mujer","Otros"])
total_reportaron = df_grouped.loc[reported_mask, "total_usuaris"].sum()
df_grouped["percentatge_reportado"] = (df_grouped["total_usuaris"]/total_reportaron)*100
df_grouped_reportado = df_grouped[df_grouped["genere"].isin(["Hombre","Mujer","Otros"])]

try:
    porcentaje_mujeres = (df_grouped_reportado.loc[df_grouped_reportado["genere"]=="Mujer","total_usuaris"].values[0] / total_reportaron) * 100
except IndexError:
    porcentaje_mujeres = 0.0

# Descargas por género
df_descargas = (
    descargas.merge(usuarios[["usuario","genero"]], on="usuario", how="left")
    .groupby("genero", as_index=False)
    .agg(total_descargas=("usuario","size"))
)
total_descargas = df_descargas["total_descargas"].sum()
descargas_mujeres = df_descargas.loc[df_descargas["genero"]=="Mujer","total_descargas"].sum()
proporcion_mujeres = (descargas_mujeres/total_descargas)*100 if total_descargas else 0.0

st.subheader(f"Les dones representen el {porcentaje_mujeres:.1f}% dels usuaris que van reportar gènere i realitzen el {proporcion_mujeres:.1f}% de les descàrregues.")

# ----------------------------------------------------------------------------------
# GRÁFICOS
# ----------------------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots(figsize=(4,4))
    ax1.pie(df_grouped_reportado["percentatge_reportado"], labels=df_grouped_reportado["genere"], autopct="%1.1f%%", startangle=90)
    ax1.set_title("Usuaris per gènere (excloent no especificat)")
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots(figsize=(4,4))
    ax2.pie(df_grouped["percentatge"], labels=df_grouped["genere"], autopct="%1.1f%%", startangle=90)
    ax2.set_title("Percentatge d'usuaris per gènere (total)")
    st.pyplot(fig2)

st.subheader("Descàrregues de dones per àmbit")

# Porcentaje de descargas de mujeres por ámbito respecto al total (excluyendo no especificados en el denominador)
df_total_desc_x_amb = (
    descargas.merge(usuarios[["usuario","genero","nomambito"]], on="usuario", how="left")
    .query("genero not in ['No respondido','No se recoge']")
    .groupby("nomambito", as_index=False)
    .agg(total_descargas=("usuario","size"))
)

df_donas = (
    descargas.merge(usuarios[["usuario","genero","nomambito"]], on="usuario", how="left")
    .query("genero == 'Mujer'")
    .groupby("nomambito", as_index=False)
    .agg(total_descargas_mujer=("usuario","size"))
    .merge(df_total_desc_x_amb, on="nomambito", how="right")
    .fillna({"total_descargas_mujer":0})
)
df_donas["porcentaje_descargas_mujer"] = (df_donas["total_descargas_mujer"] / df_donas["total_descargas"].where(df_donas["total_descargas"]!=0, np.nan))*100
df_donas = df_donas.sort_values(by="porcentaje_descargas_mujer", ascending=True)

# Polar (barras circulares)
fig3, ax3 = plt.subplots(figsize=(12,12), subplot_kw={"projection":"polar"})
ax3.set_theta_zero_location("N")
ax3.set_theta_direction(1)
ax3.set_rlabel_position(0)
ax3.set_thetagrids([], labels=[])
ax3.set_rgrids(range(len(df_donas)), labels=df_donas["nomambito"])

colors = plt.cm.viridis(np.linspace(0,1,len(df_donas)))
for i, (pct, amb, color) in enumerate(zip(df_donas["porcentaje_descargas_mujer"].fillna(0), df_donas["nomambito"], colors)):
    ax3.barh(i, (0 if np.isnan(pct) else pct) * 2*np.pi/100, label=amb, color=color)

plt.legend(bbox_to_anchor=(1,1), loc=2)

st.header("")
st.header("")

# Barras apiladas Mujeres vs Otros por ámbito
df_donas["porcentaje_descargas_otros"] = 100 - df_donas["porcentaje_descargas_mujer"].fillna(0)

fig4, ax4 = plt.subplots(figsize=(12,6))
ax4.bar(df_donas["nomambito"], df_donas["porcentaje_descargas_mujer"], label="Descàrregues per dones")
ax4.bar(df_donas["nomambito"], df_donas["porcentaje_descargas_otros"], bottom=df_donas["porcentaje_descargas_mujer"].fillna(0), alpha=0.6, label="Resta")
ax4.set_ylabel("Percentatge (%)")
ax4.set_xticklabels(df_donas["nomambito"], rotation=90)
ax4.set_title("Percentatge de descàrregues per àmbit")
ax4.set_ylim(0,100)
ax4.legend()
st.pyplot(fig4)

# Sidebar opcional
with st.sidebar:
    st.markdown("### Demo")
    st.caption("Aquesta és una demo amb dades sintètiques generades en memòria.")
    # Intenta mostrar imatge si existeix
    try:
        st.image("Imagenes/Portal.png")
    except Exception:
        st.write("")
