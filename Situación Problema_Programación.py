
#========IMPORTAMOS TODAS LAS LIBRERÍAS A UTILIZAR====================
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
)

# ==================================================
# 0. Lectura, depuración de datos y gráficas
# ==================================================

personas = pd.read_csv("demographic_info.csv")
eeg = pd.read_csv("EEG_data.csv")

#Unir los csv
#En los archivos originales uno viene como SubjectID y otro como subjectID, vamos a hacer que tengan el mismo nombre
personas.columns = personas.columns.str.strip() #Primero eliminamos los espacios que hay entre cada nombre
eeg.columns = eeg.columns.str.strip()
#Después le asignamos el mismo nombre
personas = personas.rename(columns={"subject ID": "SubjectID"})
#Volvemos ambos datos en enteros para que no halla fallos y usamos el merge para darle a entender al código que es lo mismo
eeg["SubjectID"] = eeg["SubjectID"].astype(int)
personas["SubjectID"] = personas["SubjectID"].astype(int)

df = pd.merge(eeg, personas, on="SubjectID", how="left")
print("Filas y columnas tras el merge:", df.shape) #Con esto confirmamos que se combinaron nuestras columnas

#Con estas funciones confirmamos que no existen valores duplicados tras unir ambos archivos y ensima que no hay valores faltantes o NA
print("Duplicados:", df.duplicated().sum())
print("Nulos por columna:\n", df.isnull().sum())


#Depuración de datos
#Primero eliminamos todos los valores nulos o que valgan 0 en "attention" y "meditation" ya que esto no es posible e indica una mala colocación de la banda que lee las frecuencias neuronales
for col in ["Attention", "Mediation"]:
    moda_valor = df[col].mode()[0] #Veo más conveniente usar moda para rellenar dichos datos, esperemos que no sean tantos que valgan 0
    for i in df.index:
        if df.loc[i, col] == 0:
            df.loc[i, col] = moda_valor

for num in ["SubjectID", "VideoID"]:
    df[num] = df[num].astype(str) #Convertimos el ID tanto de los usuarios como de cada video a strings para que se identifiquen como variables cualitativas

for con in ["predefinedlabel", "user-definedlabeln"]:
    nueva_lista = []
    for valor in df[con]:
        if valor == 1:
            nueva_lista.append("Confundido")
        elif valor == 0:
            nueva_lista.append("No confundido")
        else:
            nueva_lista.append(valor)
    df[con] = nueva_lista
#Estas interpretaciones justamente venían en la página web de donde sacamos estos datos

#La diadema que se uso en este programa fue la Neurosky MindSet. Según su escala oficial, en el intervalo de 1-40, la atención se interpreta como baja
#De 41 a 60 media y de 61 a 100 como alta, pasamos los datos de cuantitativa a cualitativa
niveles_atencion = []
for att in df["Attention"]:
    if 1 <= att <= 40:
        niveles_atencion.append("Baja")
    elif 40 < att <= 60:
        niveles_atencion.append("Media")
    elif 60 < att <= 100:
        niveles_atencion.append("Alta")
    else:
        niveles_atencion.append("Sin clasificar")

df["Nivel_Atencion"] = niveles_atencion
#Guardamos nuestros archivo con los datos completamente limpios
df.to_csv("eeg_depurado.csv", index=False)


# ==========================================
# GRÁFICA 1: ATENCIÓN PROMEDIO POR VIDEO
# ==========================================

# Nuestra primera gráfica muestra el grado de atención dependiendo del video
# Calculamos el promedio de Attention por cada VideoID
atencion_por_video = df.groupby("VideoID")["Attention"].mean()

print("Atención promedio con respecto al video:")
print(atencion_por_video)

faciles = [0.0, 5.0, 6.0, 8.0, 9.0]
colores = []

for vid in atencion_por_video.index:
    if float(vid) in faciles:
        colores.append("#77DD77")  # Verde suave: fácil
    else:
        colores.append("#FF6961")  # Coral suave: difícil / otros

# Creamos una gráfica de barras para observar con precisión si la atención media dentro de un vídeo es alta, media o baja
fig1, ax1 = plt.subplots(figsize=(8, 5))

ax1.bar(
    atencion_por_video.index,
    atencion_por_video.values,
    color=colores,
    edgecolor="black",
)

# Leyenda para diferenciar fáciles vs. difíciles
ax1.bar(
    [], [], color="#77DD77", edgecolor="black", label="Fáciles (0, 5, 6, 8, 9)"
)
ax1.bar(
    [],
    [],
    color="#FF6961",
    edgecolor="black",
    label="Difíciles / otros (1, 2, 3, 4, 7)",
)

#AJUSTAMOS LA LEYENDA DE LA GRÁFICA, LOS EJES Y EL TÍTULO
ax1.set_title("Atención promedio según el video (NeuroSky MindSet)")
ax1.set_xlabel("VideoID")
ax1.set_ylabel("Atención promedio (0 - 100)")
ax1.set_ylim(0, 100)
ax1.legend(fontsize=8)
ax1.grid(axis="y", linestyle="--", alpha=0.5)

#GUARDAMOS LA FIGURA EN LA MEMORIA DE LA COMPUTADORA
fig1.savefig("grafica1_atencion_video.png", dpi=300, bbox_inches="tight")
buf1 = io.BytesIO()
fig1.savefig(buf1, format="png", dpi=300, bbox_inches="tight")
plt.close(fig1)
buf1.seek(0)
imagen1 = Image(buf1, width=250, height=160)


# ==========================================
# GRÁFICA 2: ONDAS BETA1 Y CONFUSIÓN
# ==========================================

#La segunda gráfica analiza las ondas beta del cerebro, estas son las encargadas de observar el nivel de alerta o vigilia ante un estímulo externo
#la idea es observar cuál es el nivel de dichas ondas cuando se registran tanto como un grado de confusión o contrario a este
no_conf = (
    df[df["user-definedlabeln"] == "No confundido"]["Beta1"].dropna()
)
conf = df[df["user-definedlabeln"] == "Confundido"]["Beta1"].dropna()

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.boxplot(
    [no_conf, conf],
    tick_labels=["No confundido", "Confundido"]
)

#AJUSTAMOS LA LEYENDA DE LA GRÁFICA, LOS EJES Y EL TÍTULO
ax2.set_title("Distribución de la onda Beta1 según confusión reportada")
ax2.set_xlabel("Estado reportado por el estudiante")
ax2.set_ylabel("Potencia de Beta1")
ax2.set_ylim(0, 100000) #Recortamos justamente el eje Y para evitar el ruido o los datos atípicos que son extremadamente largos
ax2.grid(axis="y", linestyle="--", alpha=0.5)

#GUARDAMOS LA FIGURA EN LA MEMORIA DE LA COMPUTADORA
fig2.savefig("grafica2_beta1_confusion.png", dpi=300, bbox_inches="tight")
buf2 = io.BytesIO()
fig2.savefig(buf2, format="png", dpi=300, bbox_inches="tight")
plt.close(fig2)
buf2.seek(0)
imagen2 = Image(buf2, width=250, height=160)


# ==========================================
# GRÁFICA 3: HISTOGRAMA DE ATENCIÓN
# ==========================================

#La tercera gráfica tiene como objetivo sacar una distribución completa sobre la atención de los participantes en este experimento
# Gráfica 3: Histograma de la distribución de Attention
atencion_limpia = df["Attention"].dropna()

fig3, ax3 = plt.subplots(figsize=(8, 5))

ax3.hist(atencion_limpia, bins=20, edgecolor="black")

#GUARDAMOS LA FIGURA EN LA MEMORIA DE LA COMPUTADORA
ax3.set_title("Distribución de los niveles de atención (NeuroSky MindSet)")
ax3.set_xlabel("Puntaje de atención (0 - 100)")
ax3.set_ylabel("Frecuencia (cantidad de registros)")
ax3.grid(axis="y", linestyle="--", alpha=0.5)

fig3.savefig("grafica3_histograma_atencion.png", dpi=300, bbox_inches="tight")
buf3 = io.BytesIO()
fig3.savefig(buf3, format="png", dpi=300, bbox_inches="tight")
plt.close(fig3)
buf3.seek(0)
imagen3 = Image(buf3, width=250, height=160)


# ==========================================
# GRÁFICA 4: EVOLUCIÓN DE ATENCIÓN
# ==========================================

#En la cuarta gráfica analizaremos los niveles de atención de una persona a lo largo de todo el vídeo
sujeto_ejemplo = df["SubjectID"].unique()[0]
#Esta parte del código simplemente es otra forma de pedir los primeros datos de cada columna
video_ejemplo = df["VideoID"].unique()[0]

sesion = df[
    (df["SubjectID"] == sujeto_ejemplo) & (df["VideoID"] == video_ejemplo) #Definimos nuestro sujeto y video
]
print("Filas en esta sesión:", len(sesion))

fig4, ax4 = plt.subplots(figsize=(8, 5))

ax4.plot(range(len(sesion)), sesion["Attention"])

ax4.set_title(
    f"Evolución de la atención (SubjectID = {sujeto_ejemplo}, "
    f"VideoID = {video_ejemplo})"
)

#GUARDAMOS LA FIGURA EN LA MEMORIA DE LA COMPUTADORA
ax4.set_xlabel("Muestra / tiempo de grabación")
ax4.set_ylabel("Puntaje de atención (0 - 100)")
ax4.set_ylim(0, 100)
ax4.grid(True, linestyle="--", alpha=0.5)

fig4.savefig("grafica4_evolucion_atencion.png", dpi=300, bbox_inches="tight")
buf4 = io.BytesIO()
fig4.savefig(buf4, format="png", dpi=300, bbox_inches="tight")
plt.close(fig4)
buf4.seek(0)
imagen4 = Image(buf4, width=250, height=160)


# ==========================================
# GRÁFICA 5: ATENCIÓN VS MEDITACIÓN
# ==========================================

#La quinta gráfica, de dispersión, analiza si existe cierta correlación con la atención y meditación
datos_disp = df[["Attention", "Mediation"]].dropna()

fig5, ax5 = plt.subplots(figsize=(8, 5))

ax5.scatter(
    datos_disp["Attention"],
    datos_disp["Mediation"],
    alpha=0.25,
    s=12
)

#GUARDAMOS LA FIGURA EN LA MEMORIA DE LA COMPUTADORA
ax5.set_title("Relación entre atención y meditación (NeuroSky MindSet)")
ax5.set_xlabel("Puntaje de atención (0 - 100)")
ax5.set_ylabel("Puntaje de meditación (0 - 100)")
ax5.set_xlim(0, 100)
ax5.set_ylim(0, 100)
ax5.grid(True, linestyle="--", alpha=0.5)

fig5.savefig("grafica5_atencion_vs_meditacion.png", dpi=300, bbox_inches="tight")
buf5 = io.BytesIO()
fig5.savefig(buf5, format="png", dpi=300, bbox_inches="tight")
plt.close(fig5)
buf5.seek(0)
imagen5 = Image(buf5, width=250, height=160)


# ==========================================
# CINCO IMÁGENES LISTAS PARA REPORTLAB
# ==========================================

print("Las cinco gráficas están listas para insertarse en ReportLab.")


# ==================================================
# 1. CONFIGURACIÓN GENERAL
# ==================================================

#GUARDAMOS LA CONFIGURACIÓN DE LOS COLORES QUE VAMOS A UTILIZAR EN VARIABLES, POR COMODIDAD
AZUL = colors.HexColor("#1E3A8A")
AZUL_CLARO = colors.HexColor("#DBEAFE")
GRIS = colors.HexColor("#64748B")
GRIS_CLARO = colors.HexColor("#F1F5F9")
NEGRO = colors.HexColor("#1E293B")

FormatoTablasAnidadas = [
    ("VALIGN", (0,0), (-1,-1), "TOP"),
    ("ALIGN", (1,0), (1,0), "LEFT"),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#FFFFFF")),
    ("LEFTPADDING", (0,0), (-1,-1), 5),
    ("RIGHTPADDING", (0,0), (-1,-1), 5),
]

#ESTABLECEMOS LAS DIMENSIONES DEL DOCUMENTO A GENERAR
doc = SimpleDocTemplate(
    "reporte_laboratorio.pdf",
    pagesize=letter,
    rightMargin=2*cm,
    leftMargin=2*cm,
    topMargin=2.5*cm,
    bottomMargin=2*cm,
)

# ==================================================
# 2. ENCABEZADO Y PIE DE PÁGINA
# ==================================================

def encabezado_pie(canvas, doc):
    #Con esta función adormanos las páginas con datos que son útiles en todo el documento. En este reporte
    #los usaremos para indicar el nombre del entregable y la fecha de entrega del mismo, como encabezado y
    #pie de página, respectivamente
    canvas.saveState() #Salvamos temporalmente una configuración temporalmente requerida en nuestro canvas

    ancho, alto = letter #Declaramos las dimensiones de nuestras páginas

    # Encabezado (se omite en la portada)
    if doc.page > 1:
        canvas.setFont("Helvetica-Bold", 9) #Predisponemos la configuración de la fuente de el encabezado
        canvas.setFillColor(AZUL)

        canvas.drawString( #Definimos que queremos poner y en donde
            2*cm, alto - 1.3*cm,
            "TEC DE MONTERREY | ENTREGA SITUACIÓN PROBLEMA"
        )

        canvas.setStrokeColor(AZUL_CLARO) #Terminamos el encabezado con una linea azul que atraviesa la página horizontalmente
        canvas.line(
            2*cm, alto - 1.5*cm,
            ancho - 2*cm, alto - 1.5*cm
        )

    # Pie de página
    canvas.setStrokeColor(colors.lightgrey) #Comenzamos la configuración del pie de página con una línea que lo separa del
    canvas.line(#                            Resto del documento
        2*cm, 1.5*cm,
        ancho - 2*cm, 1.5*cm
    )

    canvas.setFont("Helvetica", 8) #Configuramos la fuente del pie de página
    canvas.setFillColor(GRIS)

    canvas.drawString( #Anotamos la fecha de entrega del documento en la parte inferior izquierda de la página
        2*cm, 1*cm,
        "4/12/2026"
    )

    canvas.drawRightString( #Anotamos el número de página en la parte inferior derecha de la página
        ancho - 2*cm, 1*cm,
        f"Página {doc.page}"
    )

    canvas.restoreState() #Restituimos la configuración de fuente original de la librería


# ==================================================
# 3. ESTILOS DE TEXTO
'''En esta sección definiremos los estilos de texto comunes según su rol en el reporte.'''
# ==================================================

estilos = getSampleStyleSheet()

titulo = ParagraphStyle(
    "Titulo",
    parent=estilos["Title"],
    fontName="Helvetica-Bold",
    fontSize=21,
    leading=26,
    textColor=AZUL,
    alignment=TA_CENTER,
    spaceAfter=12,
)

subtitulo = ParagraphStyle(
    "Subtitulo",
    parent=estilos["Normal"],
    fontSize=11,
    leading=15,
    textColor=GRIS,
    alignment=TA_CENTER,
    spaceAfter=8,
)

seccion = ParagraphStyle(
    "Seccion",
    parent=estilos["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=13,
    leading=17,
    textColor=AZUL,
    spaceBefore=12,
    spaceAfter=8,
    keepWithNext=True,
)

subseccion = ParagraphStyle(
    "Subseccion",
    parent=estilos["Heading3"],
    fontSize=11,
    textColor=NEGRO,
    spaceBefore=8,
    spaceAfter=5,
    keepWithNext=True,
)

cuerpo = ParagraphStyle(
    "Cuerpo",
    parent=estilos["Normal"],
    fontName="Helvetica",
    fontSize=10,
    leading=15,
    alignment=TA_JUSTIFY,
    textColor=NEGRO,
    spaceAfter=8,
)

texto_fuentes = ParagraphStyle(
    'TextoFuentes',
    parent=estilos['BodyText'],
    fontName='Helvetica',
    fontSize=9,
    leading=13,
    alignment=TA_LEFT,
    spaceAfter=10
)

pequeno = ParagraphStyle(
    "Pequeno",
    parent=estilos["Normal"],
    fontSize=9,
    leading=12,
    textColor=GRIS,
)

centrado = ParagraphStyle(
    "Centrado",
    alignment=TA_JUSTIFY,
)

# ==================================================
# 4. CONTENIDO DEL DOCUMENTO
# ==================================================

LogoTec = Image("InscribeTEC.png", width=12*cm, height=3*cm)
story = []
# Grafica = Image("gatito2.jpeg", width=6*cm, height=5*cm)  # Imagen no utilizada en el reporte


# ---------------- Primera página ----------------

story.append(LogoTec)#INCLUIMOS EL LOGO DE LA ESCUELA
story.append(Spacer(1, .5*cm))#DEJAMOS UN ESPACIO


#INCLUIMOS LOS REQUERIMIENTOS DE LA PORTADA. LOS CUALES INCLUYEN: NOMBRE DE LA INSTITUCIÓN, NOMBRE DE LOS INTEGRANTES, NOMBRE DE LA MATERIA
#NOMBRE DE LA ACTIVIDAD, 
story.append(Paragraph(
    "INSTITUTO TECNOLÓGICO DE ESTUDIOS SUPERIORES DE MONTERREY, CAMPUS GDL",
    titulo
))

story.append(Paragraph(
    "PENSAMIENTO ALGORITMICO TC1037.504",
    subtitulo
))

story.append(Paragraph("Un trabajo de: Gabriel Escobedo| A01648531 && Jorge Guerra | A01985317", subtitulo))

story.append(Spacer(1, 0.2*cm))

story.append(HRFlowable(
    width="100%",
    thickness=2,
    color=AZUL,
    spaceAfter=15,
))

story.append(Paragraph(
    "REPORTE DE SITUACIÓN PROBLEMA",
    titulo
))

story.append(Spacer(1, 0.2*cm))

story.append(Paragraph(#AÑADIMOS PÁRRAFO Y CONFIGURACIÓN DEL TEXTO
    "Nuestra práctica consistió en analizar una base de datos en la que "
    "se les mostraron videos a estudiantes universitarios. De entre ellos "
    "se les dividió en dos grupos: los confusos consistían en recortes de explicaciones "
    "descontextualizadas de mecánica cuántica, mientras que los no confusos "
    "abordaban temas que se consideraban dominados por los estudiantes universitarios, "
    "tales como álgebra básica o geometría. De lado de esto, se utilizó un medidor de ondas electromagnéticas "
    "para medir sus ondas emitidas asociadas con la concentración a lo largo del experimento. "
    "A continuación se explican los tipos de ondas registradas y sus interpretaciones: "
    ,
    ParagraphStyle(
        "NombrePractica",
        parent=titulo,
        fontName="Helvetica",
        fontSize=11,
        leading=11,
        alignment=TA_JUSTIFY,
        textColor=NEGRO,
    )
))

datos_generales = [#AÑADIMOS UNA TABLA
    ["TIPOS DE ONDA", "INTERPRETACIÓN"],
    ["Delta", "Sueño profundo y recuperación"],
    ["Theta", "Somnolencia, imaginación y creatividad"],
    ["Alpha1", "Relajación y calma mental"],
    ["Alpha2", "Atención relajada"],
    ["Beta1", "Atención activa y concentración"],
    ["Beta2", "Concentración intensa y pensamienyo analítico"],
    ["Gamma1 y Gamma2", "Procesamiento cognitivo e integración a la memoria"],
    ["Raw", "Corresponde a la señal EEG sin procesar"]
]

tabla_datos = Table(
    datos_generales,
    colWidths=[4*cm, 8*cm],
)

tabla_datos.setStyle(TableStyle([#CONFIGURAMOS LA ESTÉTICA DE LA TABLA
    ("BACKGROUND", (0,0), (-1,0), AZUL),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTNAME", (0,1), (0,-1), "Helvetica-Bold"),
    ("BACKGROUND", (0,1), (0,-1), GRIS_CLARO),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
    ("FONTSIZE", (0,0), (-1,-1), 9),
    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ("LEFTPADDING", (0,0), (-1,-1), 9),
    ("RIGHTPADDING", (0,0), (-1,-1), 9),
    ("TOPPADDING", (0,0), (-1,-1), 9),
    ("BOTTOMPADDING", (0,0), (-1,-1), 9),
]))
texto_Brainwaves = Paragraph(
    "En el proyecto analizamos las ondas cerebrales Delta, Theta, Alpha1, Alpha2, Beta1, Beta2, Gamma1, Gamma2 y Raw, registradas mediante una diadema NeuroSky MindSet mientras los estudiantes visualizaban videos educativos. Estas señales nos permiten identificar patrones de actividad cerebral y relacionarlos con los niveles de atención, meditación y confusión de los participantes. Nos enfocamos especialmente en la onda Beta1, analizando cómo cambia su actividad según los estados de confusión reportados por los estudiantes y los diferentes videos observados. "
    "Para clasificar los niveles de atención, utilizamos la escala de NeuroSky, que va de 0 a 100, dividiéndola en tres categorías: atención baja (1–40),"
)

tabla_formato = Table([[tabla_datos, texto_Brainwaves]],
    colWidths=[13*cm, 6*cm])

tabla_formato.setStyle(TableStyle(FormatoTablasAnidadas))
story.append(tabla_formato)

texto_Brainwavesp2 = Paragraph(
    "media (41–60) y alta (61–100). Además, los valores de cero en Attention y Mediation se sustituyeron por "
    "la moda, ya que podían representar pérdidas de señal o una mala colocación de la diadema. Por último, las bandas "
    "cerebrales se analizaron a partir de sus valores registrados para identificar patrones y posibles relaciones con los "
    "estados cognitivos de los estudiantes.",
    centrado
)
story.append(texto_Brainwavesp2)

story.append(Spacer(1, 0.5*cm))

# ==================================================
# 5. SECCIONES DEL REPORTE
# ==================================================

def agregar_seccion(nombre, texto):
    story.append(Paragraph(nombre, seccion))
    story.append(Paragraph(texto, cuerpo))


# Preguntas guía del análisis (una por cada gráfica)

agregar_seccion(
    "Preguntas que guían el análisis",
    "Con base en la problemática planteada y los datos registrados con la diadema NeuroSky MindSet, "
    "se formularon cinco preguntas clave para orientar la investigación. Cada pregunta corresponde "
    "directamente a una de las cinco gráficas presentadas en este reporte:"
)

preguntas_guia = [
    "<b>1. Gráfica 1 (Atención promedio por video):</b> ¿Cómo varía el nivel de atención promedio de los "
    "estudiantes según el video observado y existe una diferencia clara entre los videos clasificados como "
    "fáciles (no confusos) y los difíciles (confusos)?",

    "<b>2. Gráfica 2 (Distribución de Beta1 según confusión reportada):</b> ¿Existen diferencias en la "
    "distribución de la potencia de la onda cerebral Beta1 (asociada al estado de alerta y procesamiento "
    "cognitivo activo) cuando los estudiantes reportan sentirse confundidos frente a cuando no lo están?",

    "<b>3. Gráfica 3 (Histograma de los niveles de atención):</b> ¿Cómo se distribuyen globalmente los "
    "puntajes de atención de los participantes a lo largo del experimento y en qué rangos de la escala "
    "NeuroSky (baja, media o alta) se concentra la mayor parte de los registros?",

    "<b>4. Gráfica 4 (Evolución de la atención en una sesión):</b> ¿Cómo fluctúa el nivel de atención de "
    "un estudiante a lo largo del tiempo durante la reproducción de un mismo video, en contraste con lo que "
    "refleja un promedio general?",

    "<b>5. Gráfica 5 (Relación entre atención y meditación):</b> ¿Existe una relación lineal o correlación "
    "evidente entre el nivel de atención y el nivel de meditación (relajación) registrados simultáneamente "
    "en los participantes?",
]

for pregunta in preguntas_guia:
    story.append(Paragraph(pregunta, cuerpo))

story.append(Spacer(1, 0.3*cm))


# 1. Objetivos / Gráfica 1

agregar_seccion(
    "Atención promedio según el video.",
    "Para la primera gráfica, comparamos la atención promedio de los participantes en cada uno de los videos.")

texto_Graph = Paragraph(
    "En esta gráfica, la atención promedio correspondiente a los videos considerados no confusos se muestra "
    "en verde; en contraste, la de los considerados confusos se muestra en rojo.<br/><br/>Tras haber observado los videos de cada participante y analizado nuestra gráfica de barras, "
    "la cual evalúa el promedio de atención en función de cada video, podemos concluir que no existe una correlación evidente entre el nivel de atención y el grado de confusión que genera un video."
    "<br/><br/>Esto podría deberse a que la disminución de la atención está relacionada con otros factores y no necesariamente con la confusión del contenido. Por ejemplo, en el video número tres se",
    centrado
)

tabla_Gráfica = Table([[imagen1, texto_Graph]],
    colWidths=[9*cm, 11*cm])

tabla_Gráfica.setStyle(TableStyle(FormatoTablasAnidadas))
story.append(tabla_Gráfica)
story.append(Paragraph("observa un"
    " nivel de atención considerablemente bajo; sin embargo, esto también podría explicarse por las características del "
    "propio video, ya que consistía únicamente en una pantalla negra mientras se realizaba una sumatoria. "
    "Por lo tanto, es posible que el formato y la naturaleza del estímulo hayan influido en los niveles de atención registrados.",
    centrado
))

#-------------------------------------------------------------------------------------------------------------------------------------------------

agregar_seccion(
    "Distribución de Beta1 según confusión reportada",
    "Se muestra la distribución de la actividad cerebral Beta1 según si los participantes reportaron sentirse confundidos "
    "o no. Esto permite observar posibles diferencias entre ambos grupos.")

texto_Graph = Paragraph(
    "Compara la distribución de la potencia de la onda cerebral Beta1 entre los registros en los que el "
    "participante se identificó como «No confundido» y «Confundido» (user-definedlabeln). Para facilitar la "
    "interpretación de los datos, se estableció un límite de 100,000 en el eje Y, con el propósito de evitar "
    "que los valores atípicos extremos afectaran la visualización de la gráfica. "
    "Las ondas Beta están asociadas con los estados de alerta y vigilia, así como con el "
    "procesamiento cognitivo activo ante estímulos externos. Al comparar ambas categorías, es posible "
    "identificar las variaciones en la mediana, el rango intercuartílico (que representa el 50 % central de "
    "los datos) y la dispersión de los valores en función de la confusión reportada por los participantes. De "
    "esta manera, se obtiene una perspectiva neurofisiológica complementaria al análisis",
    centrado
)

tabla_Gráfica = Table([[imagen2, texto_Graph]],
    colWidths=[9*cm, 11*cm])

tabla_Gráfica.setStyle(TableStyle(FormatoTablasAnidadas))
story.append(tabla_Gráfica)
story.append(Paragraph(
    "del puntaje global de atención.", centrado))

#----------------------------------------------------------------------------------------------------------------

agregar_seccion(
    "Distribución de los niveles de atención",
    "El histograma muestra la frecuencia con la que aparecen los distintos niveles de atención registrados. "
    "Permite identificar en qué rangos se concentran la mayoría de las observaciones.")

texto_Graph = Paragraph(
    "La gráfica representa la distribución de los niveles de atención registrados durante las grabaciones de "
    "los participantes, utilizando la variable Attention, cuyos valores se encuentran en una escala de 0 a "
    "100. Para su elaboración, los datos se agruparon en 20 intervalos (bins), cada uno correspondiente a un "
    "rango de puntuaciones. Mediante un histograma, se muestra la frecuencia de los registros en cada "
    "intervalo, es decir, cuántas veces se presentó cada rango de atención. Asimismo, se utilizaron bordes "
    "negros para delimitar visualmente cada intervalo y facilitar su interpretación. <br/><br/>"
    "La distribución permite identificar cuáles fueron los niveles de atención más "
    "frecuentes durante las grabaciones. Se observa una concentración importante de "
    "registros en los valores más bajos, aproximadamente entre 0 y 5, así como", centrado
)

tabla_Gráfica = Table([[imagen3, texto_Graph]],
    colWidths=[9*cm, 11*cm])

tabla_Gráfica.setStyle(TableStyle(FormatoTablasAnidadas))
story.append(tabla_Gráfica)
story.append(Paragraph(
    "una mayor "
    "acumulación de observaciones en los rangos intermedios, principalmente entre 25 y 65. "
    "Por otro lado, se identifica una frecuencia considerablemente menor en los valores "
    "superiores a 80. Esto indica que los niveles de atención muy elevados fueron poco "
    "frecuentes en los registros analizados. En conjunto, esta distribución permite "
    "reconocer las tendencias generales de atención de los participantes e identificar los "
    "rangos en los que se concentró la mayor parte de las observaciones.",
    centrado))

#----------------------------------------------------------------------------------------------------------

agregar_seccion(
    "Evolución de la atención en una sesión ",
    "Esta gráfica muestra cómo cambia la atención a lo largo de las muestras de un participante durante un video. Permite observar las "
    "fluctuaciones del nivel de atención durante la sesión.")

texto_Graph = Paragraph(
    "La gráfica representa la evolución del nivel de atención de un participante a lo largo de una sesión "
    "específica de visualización de un video. Para su elaboración, se seleccionaron los registros "
    "correspondientes a un participante identificado mediante su SubjectID y a un video determinado mediante "
    "su VideoID (por ejemplo, SubjectID = 0 y VideoID = 0.0). Posteriormente, se graficaron los valores de la "
    "variable Attention en función de las muestras consecutivas registradas durante la sesión, considerando "
    "que cada muestra corresponde a un intervalo de 0.5 segundos. De esta manera, se obtiene una "
    "representación temporal de los cambios en los niveles de atención durante la reproducción del video.",
    centrado
)

tabla_Gráfica = Table([[imagen4, texto_Graph]],
    colWidths=[9*cm, 11*cm])#FUNCIÓN QUE DISTRIBUYE LA PROPORCIÓN DEL USO DEL ESPACIO ENTRE LOS ELEMENTOS DE LA TABLA.

tabla_Gráfica.setStyle(TableStyle(FormatoTablasAnidadas))
story.append(tabla_Gráfica)
story.append(Paragraph("Esta gráfica permite analizar cómo varía la atención de un participante a lo largo de "
    "una misma sesión, a diferencia de los análisis basados en promedios generales, que no "
    "permiten identificar las fluctuaciones que ocurren en momentos específicos. Se pueden "
    "observar incrementos y disminuciones en los niveles de atención, así como variaciones "
    "considerables entre diferentes momentos del video. Por ejemplo, pueden presentarse "
    "picos de atención cerca de la mitad de la sesión, seguidos de descensos pronunciados "
    "en otros intervalos. Esto permite identificar que la atención no permanece constante "
    "durante toda la reproducción, sino que experimenta fluctuaciones a lo largo del tiempo.",
    centrado))

#----------------------------------------------------------------------------------------------------------

agregar_seccion(
    "Relación entre atención y meditación",
    "El diagrama de dispersión compara los valores de atención y meditación registrados en cada observación. Permite explorar si existe "
    "algún patrón o relación entre ambas variables.")

texto_Graph = Paragraph(
    "La gráfica representa la relación entre los niveles de atención (Attention) y meditación (Mediation) "
    "registrados simultáneamente durante las sesiones de los participantes. Ambas variables se encuentran en "
    "una escala de 0 a 100 y representan mediciones obtenidas mediante una diadema de registro de actividad "
    "cerebral. Para su elaboración, se utilizó un diagrama de dispersión (scatter plot), en el que cada punto "
    "representa un par de valores de atención y meditación correspondientes al mismo instante de captura. "
    "Asimismo, se estableció un nivel de transparencia de 0.25 (alpha=0.25) y un tamaño de punto de 12 "
    "(s=12), con el propósito de facilitar la identificación de las zonas donde existe una mayor "
    "concentración de registros.",
    centrado
)

tabla_Gráfica = Table([[imagen5, texto_Graph]],
    colWidths=[9*cm, 11*cm])

tabla_Gráfica.setStyle(TableStyle(FormatoTablasAnidadas))
story.append(tabla_Gráfica)
story.append(Paragraph("Qué nos dice a fondo: Permite evaluar si existe una relación lineal clara entre estar "
    "atento y estar en un estado de meditación/relajación medido por la diadema. Los puntos "
    "no siguen una tendencia diagonal marcada (ni claramente creciente ni decreciente), "
    "sino que se concentran principalmente en una nube intermedia (atención ~20–80 y "
    "meditación ~30–75) con franjas verticales por los valores discretos del sensor, "
    "indicando que un mayor puntaje de atención no implica automáticamente mayor o menor "
    "meditación.",
    centrado))

#----------------------------------------------------------------------------------------------------------
# Propuestas de acción basadas en los hallazgos

agregar_seccion(
    "Propuestas de acción basadas en los hallazgos",
    "Considerando el contexto de una institución educativa o plataforma de aprendizaje en línea que diseña "
    "videos instruccionales, y en respuesta directa a las preguntas planteadas y a los resultados obtenidos "
    "en cada gráfica, se proponen las siguientes acciones prácticas y factibles:"
)

propuestas_accion = [
    "<b>1. Rediseñar el formato visual de los videos con menor atención (Pregunta 1):</b> Dado que la "
    "atención promedio no mostró una correlación directa con la dificultad del contenido y sí pareció verse "
    "afectada por el estímulo visual (como en el video 3, compuesto únicamente por una pantalla negra y una "
    "sumatoria), se recomienda establecer lineamientos mínimos de diseño audiovisual —apoyos gráficos, "
    "transiciones y claridad visual— antes de atribuir la baja atención únicamente a la complejidad del tema.",

    "<b>2. Evaluar contenidos piloto combinando métricas de alerta y autorreporte de confusión (Pregunta 2):</b> "
    "Puesto que la onda Beta1 ofrece una perspectiva neurofisiológica complementaria al puntaje global de "
    "atención, conviene cruzar en pruebas piloto los indicadores de actividad cognitiva con preguntas breves "
    "de comprensión al finalizar cada cápsula, facilitando la detección temprana de explicaciones que "
    "requieran mayor claridad.",

    "<b>3. Incorporar dinámicas activas y controles de calidad en la medición (Pregunta 3):</b> Al "
    "concentrarse la mayoría de los registros en rangos de atención bajos e intermedios (principalmente "
    "entre 25 y 65) y presentarse muy pocos puntajes superiores a 80, se sugiere sustituir explicaciones "
    "extensas y pasivas por elementos interactivos como preguntas rápidas o ejercicios guiados. Asimismo, "
    "ante la acumulación de registros muy bajos (0 a 5), se recomienda estandarizar la calibración y "
    "colocación de la diadema antes de cada prueba para reducir pérdidas de señal.",

    "<b>4. Fragmentar las lecciones en microcápsulas y ubicar conceptos clave estratégicamente (Pregunta 4):</b> "
    "Debido a que la atención de un mismo estudiante presenta picos y descensos pronunciados a lo largo de "
    "una misma sesión, se propone dividir los videos largos en bloques cortos, ubicar las ideas principales "
    "en los momentos de mayor concentración e introducir cambios de ritmo o ejemplos breves para sostener el "
    "enfoque antes de las caídas.",

    "<b>5. Equilibrar exigencia cognitiva y pausas de descanso sin asumir que son opuestas (Pregunta 5):</b> "
    "Al no existir una relación lineal marcada entre atención y meditación, no debe asumirse que un "
    "estudiante relajado está distraído ni que exigir mayor concentración reduce automáticamente la calma. "
    "La plataforma puede diseñar secuencias de estudio que alternen bloques de enfoque activo con pausas "
    "breves de asimilación para mantener el desempeño sin generar fatiga mental.",
]

for propuesta in propuestas_accion:
    story.append(Paragraph(propuesta, cuerpo))

story.append(Spacer(1, 0.3*cm))

#----------------------------------------------------------------------------------------------------------

story.append(Paragraph("Conclusión", seccion))

story.append(HRFlowable(
    width="100%",
    thickness=2,
    color=AZUL,
    spaceAfter=15,
))

story.append(Paragraph("A partir del análisis realizado, fue posible obtener una perspectiva más amplia sobre el comportamiento de los niveles de "
    "atención y de algunas mediciones de actividad cerebral durante la visualización de diferentes videos. Mediante las cinco "
    "gráficas elaboradas, se identificaron variaciones en los promedios de atención entre los distintos estímulos, diferencias "
    "en la distribución de la actividad Beta1 según la confusión reportada y fluctuaciones en los niveles de atención a lo "
    "largo de una sesión individual. Asimismo, se exploró la distribución general de los puntajes de atención y su posible "
    "relación con los niveles de meditación registrados.", centrado))
story.append(Spacer(1, 0.2*cm))

story.append(Paragraph("En conjunto, estos resultados permiten apreciar que el análisis de los registros EEG puede aportar información interesante "
    "para estudiar las respuestas de los participantes ante distintos estímulos audiovisuales. Aunque no todas las variables "
    "presentan relaciones evidentes entre sí y todavía sería necesario realizar pruebas estadísticas adicionales para confirmar "
    "algunas de las observaciones, las gráficas permitieron reconocer patrones, comparar comportamientos y comprender mejor la "
    "información contenida en los archivos originales.", centrado))
story.append(Spacer(1, 0.2*cm))

story.append(Paragraph("Consideramos que el ejercicio resultó útil, no solamente por los resultados obtenidos, sino también porque permitió "
    "transformar una cantidad considerable de registros individuales en representaciones visuales más fáciles de interpretar. "
    "Esto facilitó la identificación de tendencias y posibles diferencias que habrían sido más difíciles de reconocer mediante "
    "la revisión directa de las tablas de datos. Finalmente, el trabajo deja abierta la posibilidad de profundizar en el "
    "estudio, incorporando nuevas comparaciones y herramientas estadísticas que permitan comprender con mayor precisión cómo se "
    "relacionan la atención, la confusión reportada y la actividad cerebral durante la exposición a diferentes estímulos.", centrado))

#===================AÑADIMOS REFERENCIAS==============================

story.append(Paragraph("Referencias", seccion))

story.append(HRFlowable(
    width="100%",
    thickness=2,
    color=AZUL,
    spaceAfter=15,
))

story.append(Paragraph(
    "Wang, H. (2018, 28 de marzo). Confused student EEG brainwave data [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/wanghaohan/confused-eeg",
    texto_fuentes
))

doc.build(#CONSTRUIMOS EL DOCUMENTO UNIENDO LOS ENCABEZADOS, LOS PIE DE PÁGINA Y EL CUERPO
    story,
    onFirstPage=encabezado_pie,
    onLaterPages=encabezado_pie,
)