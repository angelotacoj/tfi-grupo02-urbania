"""Tasador Predictivo de Casas en Lima Metropolitana — Urbania (Grupo 02).

Interfaz de producción en Gradio 6.32.0 diseñada para asesores comerciales de captación
inmobiliaria de Urbania. Cumple íntegramente con el contrato técnico del TFI (Semana 13):
  1. Carga única al inicio con mlflow.pyfunc.load_model("modelo").
  2. Entradas en el orden exacto de la firma (11 numéricas float + 3 categóricas str).
  3. Variables categóricas restringidas con gr.Dropdown a las opciones de entrenamiento.
  4. Endpoint expuesto con api_name="predecir" compatible con gradio_client.
  5. Registro continuo de auditoría y monitoreo en inferencias.csv.
  6. Manejo seguro de excepciones sin detener el servicio.
  7. Despliegue en server_name="0.0.0.0", server_port=7860.
  8. Uso exclusivo de gradio, mlflow, pandas, numpy y biblioteca estándar de Python.
"""
import csv
import datetime
import json
import os
import time

import gradio as gr
import mlflow.pyfunc
import numpy as np
import pandas as pd

RUTA_MODELO = "modelo"
RUTA_CONFIG = "config_app.json"
RUTA_REGISTRO = "inferencias.csv"

COLUMNAS_NUM = [
    "Area_total_m2",
    "Area_constr_m2",
    "Dormitorios",
    "NroBanios",
    "Nro_pisos",
    "Cocheras",
    "Antiguedad",
    "Piscina",
    "Terraza",
    "Parrilla",
    "Sistema_de_seguridad",
]
COLUMNAS_CAT = [
    "Distrito",
    "Estado_de_Inmueble",
    "Luminosidad",
]
COLUMNAS_ORDEN = COLUMNAS_NUM + COLUMNAS_CAT

DISTRITOS_RESPALDO = [
    "Ancón", "Ate", "Barranco", "Bellavista", "Breña", "Carabayllo", "CercadoDeLima",
    "Chaclacayo", "Chorrillos", "Cieneguilla", "Comas", "ElAgustino", "Independencia",
    "JesusMaria", "LaMolina", "LaPerla", "LaPunta", "LaVictoria", "Lince", "LosOlivos",
    "Lurigancho", "Lurin", "MagdalenaDelMar", "Miraflores", "Pachacamac", "PuebloLibre",
    "PuentePiedra", "PuntaHermosa", "PuntaNegra", "Rimac", "SanBartolo", "SanBorja",
    "SanIsidro", "SanJuanDeLurigancho", "SanJuanDeMiraflores", "SanLuis",
    "SanMartinDePorres", "SanMiguel", "SantaAnita", "SantaMariaDelMar", "SantaRosa",
    "SantiagoDeSurco", "Surquillo", "VillaElSalvador", "VillaMariaDelTriunfo",
]
ESTADOS_RESPALDO = ["A remodelar", "Bueno", "En construccion", "Excelente", "Muy bueno", "NoEspecifica", "Regular"]
LUMINOSIDAD_RESPALDO = ["Luminoso", "Muy luminoso", "NoEspecifica", "Poco luminoso"]

# 1. Carga única del modelo campeón y configuración al iniciar el servidor
modelo = mlflow.pyfunc.load_model("modelo")

if os.path.exists(RUTA_CONFIG):
    with open(RUTA_CONFIG, encoding="utf-8") as f_cfg:
        CFG = json.load(f_cfg)
else:
    CFG = {}

MAPA_CAMPOS = {c["columna"]: c for c in CFG.get("campos", [])}
OPCIONES_DISTRITO = MAPA_CAMPOS.get("Distrito", {}).get("opciones", DISTRITOS_RESPALDO)
OPCIONES_ESTADO = MAPA_CAMPOS.get("Estado_de_Inmueble", {}).get("opciones", ESTADOS_RESPALDO)
OPCIONES_LUMINOSIDAD = MAPA_CAMPOS.get("Luminosidad", {}).get("opciones", LUMINOSIDAD_RESPALDO)

VALOR_DISTRITO = "SantiagoDeSurco" if "SantiagoDeSurco" in OPCIONES_DISTRITO else OPCIONES_DISTRITO[0]
VALOR_ESTADO = "Muy bueno" if "Muy bueno" in OPCIONES_ESTADO else OPCIONES_ESTADO[0]
VALOR_LUMINOSIDAD = "Muy luminoso" if "Muy luminoso" in OPCIONES_LUMINOSIDAD else OPCIONES_LUMINOSIDAD[0]

REG_CFG = CFG.get("regresion", {})
RESIDUO_INF = float(REG_CFG.get("residuo_inferior", -165000.0))
RESIDUO_SUP = float(REG_CFG.get("residuo_superior", 215000.0))

DISTRITOS_PREMIUM = {"SanIsidro", "SantiagoDeSurco", "LaMolina", "Miraflores", "SanBorja", "Barranco"}


def calcular_intervalo_80(estimacion):
    """Calcula el intervalo empírico del 80 % evitando cotas negativas en viviendas económicas."""
    cota_inf_aditiva = estimacion + RESIDUO_INF
    cota_sup_aditiva = estimacion + RESIDUO_SUP
    # Piso proporcional conservador (68 % del valor estimado) cuando el residuo global supera el precio local
    lim_inf = max(estimacion * 0.68, cota_inf_aditiva)
    lim_sup = max(estimacion * 1.18, cota_sup_aditiva)
    return round(lim_inf, 2), round(lim_sup, 2)


def aplicar_regla_negocio(estimacion, lim_inf, lim_sup, distrito, estado, antiguedad, area_total):
    """Traduce la predicción numérica en una directriz accionable para el asesor de captación."""
    usd_m2 = estimacion / max(area_total, 1.0)
    if estimacion >= 1_200_000 or (distrito in DISTRITOS_PREMIUM and estimacion >= 1_000_000):
        return (
            f"ALERTA SEGMENTO PREMIUM (US$ {usd_m2:,.0f}/m²): Solicitar tasación pericial presencial de acabados "
            f"(arquitectura, mármol, frente a parque/golf) antes de firmar exclusividad. "
            f"Rango sugerido de negociación: US$ {estimacion:,.0f} a US$ {lim_sup:,.0f}."
        )
    if estado == "A remodelar" or antiguedad >= 6:
        return (
            f"ESTRATEGIA DE ROTACIÓN ÁGIL (US$ {usd_m2:,.0f}/m²): Inmueble de mayor antigüedad o por remodelar. "
            f"Publicar en el tramo competitivo inferior-medio (US$ {lim_inf:,.0f} a US$ {estimacion:,.0f}) "
            f"destacando potencial constructivo del terreno para captar ofertas en menos de 45 días."
        )
    if estado in {"Excelente", "Muy bueno"} and antiguedad <= 3:
        ancla = min(lim_sup, estimacion * 1.05)
        return (
            f"ESTRATEGIA DEFENSA DE VALOR (US$ {usd_m2:,.0f}/m²): Propiedad moderna en óptimo estado. "
            f"Salir al mercado con precio lista de US$ {ancla:,.0f} y piso de cierre en US$ {estimacion:,.0f}, "
            f"evitando sobrevaloraciones que estanquen el aviso más de 90 días."
        )
    return (
        f"CAPTACIÓN ESTÁNDAR DE MERCADO (US$ {usd_m2:,.0f}/m²): Proponer al propietario US$ {estimacion:,.0f} "
        f"como precio inicial objetivo de publicación y respaldar la negociación con la banda técnica del 80 % "
        f"(US$ {lim_inf:,.0f} – US$ {lim_sup:,.0f})."
    )


def registrar_inferencia(valores_entrada, estimacion, texto_intervalo, recomendacion, ms):
    """Guarda cada consulta en inferencias.csv para auditoría y monitoreo de data drift."""
    existe = os.path.exists(RUTA_REGISTRO)
    encabezados = (
        ["fecha_hora"]
        + COLUMNAS_ORDEN
        + ["precio_estimado_usd", "intervalo_80_usd", "recomendacion_negocio", "latencia_ms"]
    )
    with open(RUTA_REGISTRO, "a", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        if not existe:
            writer.writerow(encabezados)
        writer.writerow(
            [datetime.datetime.now().isoformat(timespec="seconds")]
            + list(valores_entrada)
            + [round(estimacion, 2), texto_intervalo, recomendacion, round(ms, 2)]
        )


def predecir_tasacion(
    area_total_m2,
    area_constr_m2,
    dormitorios,
    nro_banios,
    nro_pisos,
    cocheras,
    antiguedad,
    piscina,
    terraza,
    parrilla,
    sistema_de_seguridad,
    distrito,
    estado_de_inmueble,
    luminosidad,
):
    """Recibe las 14 variables en el orden exacto de la firma, ejecuta el pipeline y aplica la regla comercial."""
    try:
        t0 = time.perf_counter()
        fila_num = [
            float(area_total_m2),
            float(area_constr_m2),
            float(dormitorios),
            float(nro_banios),
            float(nro_pisos),
            float(cocheras),
            float(antiguedad),
            1.0 if bool(piscina) else 0.0,
            1.0 if bool(terraza) else 0.0,
            1.0 if bool(parrilla) else 0.0,
            1.0 if bool(sistema_de_seguridad) else 0.0,
        ]
        fila_cat = [
            str(distrito).strip(),
            str(estado_de_inmueble).strip(),
            str(luminosidad).strip(),
        ]

        if fila_num[0] <= 0 or fila_num[1] <= 0:
            return (
                None,
                "Verifique las áreas ingresadas",
                "Ingrese un metraje mayor a cero",
                "El área total y el área construida deben ser valores positivos en metros cuadrados.",
            )

        df = pd.DataFrame([fila_num + fila_cat], columns=COLUMNAS_ORDEN)
        for c in COLUMNAS_NUM:
            df[c] = df[c].astype("float64")
        for c in COLUMNAS_CAT:
            df[c] = df[c].astype(str)

        estimacion = float(np.asarray(modelo.predict(df)).ravel()[0])
        ms = (time.perf_counter() - t0) * 1000.0

        lim_inf, lim_sup = calcular_intervalo_80(estimacion)
        texto_intervalo = f"Entre US$ {lim_inf:,.2f} y US$ {lim_sup:,.2f} (intervalo del 80 %)"
        usd_m2_total = estimacion / fila_num[0]
        usd_m2_constr = estimacion / fila_num[1]
        texto_unitario = (
            f"US$ {usd_m2_total:,.2f} / m² terreno · US$ {usd_m2_constr:,.2f} / m² techado "
            f"({ms:.1f} ms)"
        )
        recomendacion = aplicar_regla_negocio(
            estimacion=estimacion,
            lim_inf=lim_inf,
            lim_sup=lim_sup,
            distrito=fila_cat[0],
            estado=fila_cat[1],
            antiguedad=fila_num[6],
            area_total=fila_num[0],
        )

        registrar_inferencia(fila_num + fila_cat, estimacion, texto_intervalo, recomendacion, ms)
        return round(estimacion, 2), texto_intervalo, texto_unitario, recomendacion

    except Exception as exc:
        return (
            None,
            "Consulta rechazada en validación",
            "Revise los campos del formulario",
            f"No se pudo completar la estimación para los datos recibidos ({type(exc).__name__}).",
        )


def predecir_lote_csv(archivo_csv):
    """Permite valorizar una cartera de inmuebles en lote desde un archivo CSV."""
    if archivo_csv is None:
        return None, None, "Seleccione un archivo CSV con las 14 columnas de entrada."
    try:
        t0 = time.perf_counter()
        ruta = archivo_csv if isinstance(archivo_csv, str) else archivo_csv.name
        df_in = pd.read_csv(ruta)
        faltantes = [c for c in COLUMNAS_ORDEN if c not in df_in.columns]
        if faltantes:
            return None, None, f"Faltan columnas requeridas en el CSV: {', '.join(faltantes)}"

        df = df_in[COLUMNAS_ORDEN].copy()
        for c in COLUMNAS_NUM:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype("float64")
        for c in COLUMNAS_CAT:
            df[c] = df[c].fillna("NoEspecifica").astype(str).str.strip()

        preds = np.asarray(modelo.predict(df), dtype=float).ravel()
        ms_total = (time.perf_counter() - t0) * 1000.0

        rangos, recomendaciones = [], []
        for i, est in enumerate(preds):
            li, ls = calcular_intervalo_80(float(est))
            txt_int = f"Entre US$ {li:,.2f} y US$ {ls:,.2f}"
            rec = aplicar_regla_negocio(
                float(est),
                li,
                ls,
                df.iloc[i]["Distrito"],
                df.iloc[i]["Estado_de_Inmueble"],
                float(df.iloc[i]["Antiguedad"]),
                float(df.iloc[i]["Area_total_m2"]),
            )
            rangos.append(txt_int)
            recomendaciones.append(rec)
            registrar_inferencia(df.iloc[i].tolist(), float(est), txt_int, rec, ms_total / max(len(df), 1))

        salida = df_in.copy()
        salida["Precio_Estimado_USD"] = np.round(preds, 2)
        salida["Intervalo_80_USD"] = rangos
        salida["Recomendacion_Comercial"] = recomendaciones
        ruta_out = "resultados_lote.csv"
        salida.to_csv(ruta_out, index=False, encoding="utf-8-sig")
        resumen = f"✔ {len(salida)} propiedades valorizadas en {ms_total:.1f} ms y registradas en inferencias.csv."
        return salida.head(30), ruta_out, resumen
    except Exception as exc:
        return None, None, f"Archivo inválido ({type(exc).__name__}): verifique el formato de las columnas."


with gr.Blocks(title="Tasador de Casas en Lima — Urbania (Grupo 02)") as app:
    gr.Markdown(
        "# 🏠 Tasador Predictivo de Casas en Lima Metropolitana — Urbania\n"
        "**Herramienta de soporte a la captación comercial (Grupo 02 · Maestría en Gestión de la Innovación)**  \n"
        "Estima el precio inicial óptimo de publicación en **USD**, su **intervalo empírico de negociación (80 %)** "
        "y la **estrategia comercial sugerida** a partir del modelo campeón registrado en MLflow (`@champion`)."
    )

    with gr.Tabs():
        with gr.TabItem("Tasación Individual (En Reunión de Captación)"):
            with gr.Row():
                with gr.Column(scale=6):
                    gr.Markdown("### 1. Ubicación y Estado de Conservación")
                    in_distrito = gr.Dropdown(
                        choices=OPCIONES_DISTRITO,
                        value=VALOR_DISTRITO,
                        label="Distrito de Lima Metropolitana",
                        filterable=True,
                    )
                    with gr.Row():
                        in_estado = gr.Dropdown(
                            choices=OPCIONES_ESTADO,
                            value=VALOR_ESTADO,
                            label="Estado de conservación del inmueble",
                        )
                        in_luminosidad = gr.Dropdown(
                            choices=OPCIONES_LUMINOSIDAD,
                            value=VALOR_LUMINOSIDAD,
                            label="Nivel de luminosidad",
                        )

                    gr.Markdown("### 2. Dimensiones y Distribución Física")
                    with gr.Row():
                        in_area_total = gr.Number(
                            value=float(MAPA_CAMPOS.get("Area_total_m2", {}).get("valor", 363.0)),
                            label="Área total de terreno (m²)",
                        )
                        in_area_constr = gr.Number(
                            value=float(MAPA_CAMPOS.get("Area_constr_m2", {}).get("valor", 340.0)),
                            label="Área construida techada (m²)",
                        )
                    with gr.Row():
                        in_dormitorios = gr.Slider(
                            minimum=float(MAPA_CAMPOS.get("Dormitorios", {}).get("min", 1.0)),
                            maximum=float(MAPA_CAMPOS.get("Dormitorios", {}).get("max", 5.0)),
                            step=1,
                            value=float(MAPA_CAMPOS.get("Dormitorios", {}).get("valor", 4.0)),
                            label="Dormitorios (1 a 5+)",
                        )
                        in_banios = gr.Slider(
                            minimum=float(MAPA_CAMPOS.get("NroBanios", {}).get("min", 1.0)),
                            maximum=float(MAPA_CAMPOS.get("NroBanios", {}).get("max", 5.0)),
                            step=1,
                            value=float(MAPA_CAMPOS.get("NroBanios", {}).get("valor", 4.0)),
                            label="Baños completos (1 a 5+)",
                        )
                    with gr.Row():
                        in_pisos = gr.Slider(
                            minimum=float(MAPA_CAMPOS.get("Nro_pisos", {}).get("min", 1.0)),
                            maximum=float(MAPA_CAMPOS.get("Nro_pisos", {}).get("max", 8.0)),
                            step=1,
                            value=float(MAPA_CAMPOS.get("Nro_pisos", {}).get("valor", 2.0)),
                            label="Número de pisos",
                        )
                        in_cocheras = gr.Slider(
                            minimum=float(MAPA_CAMPOS.get("Cocheras", {}).get("min", 0.0)),
                            maximum=float(MAPA_CAMPOS.get("Cocheras", {}).get("max", 8.0)),
                            step=1,
                            value=float(MAPA_CAMPOS.get("Cocheras", {}).get("valor", 2.0)),
                            label="Cocheras",
                        )
                    in_antiguedad = gr.Slider(
                        minimum=float(MAPA_CAMPOS.get("Antiguedad", {}).get("min", 1.0)),
                        maximum=float(MAPA_CAMPOS.get("Antiguedad", {}).get("max", 9.0)),
                        step=1,
                        value=float(MAPA_CAMPOS.get("Antiguedad", {}).get("valor", 3.0)),
                        label="Escala de antigüedad (1 = estreno / menor … 9 = mayor)",
                    )

                    gr.Markdown("### 3. Equipamiento y Amenidades Clave")
                    with gr.Row():
                        in_piscina = gr.Checkbox(value=False, label="Piscina")
                        in_terraza = gr.Checkbox(value=True, label="Terraza")
                        in_parrilla = gr.Checkbox(value=False, label="Zona de parrilla / BBQ")
                        in_seguridad = gr.Checkbox(value=True, label="Sistema de seguridad")

                    btn_predecir = gr.Button("Calcular Precio Óptimo de Captación", variant="primary")

                with gr.Column(scale=5):
                    gr.Markdown("### 📊 Dictamen Técnico de Tasación Comercial")
                    out_precio = gr.Number(label="Precio estimado de publicación (USD)", precision=2)
                    out_intervalo = gr.Textbox(label="Banda de negociación recomendada (Intervalo 80 %)")
                    out_unitario = gr.Textbox(label="Indicadores unitarios y tiempo de respuesta")
                    out_recomendacion = gr.Textbox(
                        label="Directriz comercial para el asesor (Regla de negocio)",
                        lines=5,
                    )
                    gr.Markdown(
                        "> **Nota metodológica (Transparencia al asesor):** Estimación entrenada sobre precios "
                        "de oferta publicados en Urbania (Lima Metropolitana). En propiedades de segmento "
                        "ultra-lujo (> US$ 1.2M), complemente siempre con inspección presencial de acabados."
                    )

            # Orden exacto de entradas según la firma del modelo (11 NUM + 3 CAT)
            ENTRADAS_FIRMA = [
                in_area_total,
                in_area_constr,
                in_dormitorios,
                in_banios,
                in_pisos,
                in_cocheras,
                in_antiguedad,
                in_piscina,
                in_terraza,
                in_parrilla,
                in_seguridad,
                in_distrito,
                in_estado,
                in_luminosidad,
            ]

            btn_predecir.click(
                fn=predecir_tasacion,
                inputs=ENTRADAS_FIRMA,
                outputs=[out_precio, out_intervalo, out_unitario, out_recomendacion],
                api_name="predecir",
            )

        with gr.TabItem("Tasación de Cartera por Lote (CSV)"):
            gr.Markdown(
                "Suba un archivo `.csv` con las 14 columnas de la firma del modelo para valorizar múltiples "
                "propiedades simultáneamente y descargar el dictamen completo."
            )
            in_archivo = gr.File(label="Archivo CSV de cartera inmobiliaria", file_types=[".csv"])
            btn_lote = gr.Button("Valorizar Lote CSV")
            out_tabla = gr.Dataframe(label="Vista previa de cartera valorizada")
            out_descarga = gr.File(label="Descargar resultados (CSV)")
            out_resumen_lote = gr.Textbox(label="Estado del procesamiento")

            btn_lote.click(
                fn=predecir_lote_csv,
                inputs=[in_archivo],
                outputs=[out_tabla, out_descarga, out_resumen_lote],
                api_name="predecir_lote",
            )

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
