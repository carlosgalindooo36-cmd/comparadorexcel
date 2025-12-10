# app.py
import pandas as pd
from thefuzz import process, fuzz
from flask import Flask, render_template, request, Response, stream_with_context, jsonify, send_file
import json
import io
import uuid

# Inicializamos la aplicación Flask
app = Flask(__name__)

# Caché en memoria para almacenar los resultados temporalmente.
# En una aplicación de producción, se usaría algo más robusto como Redis.
RESULTS_CACHE = {}

import re
# --- Nueva Función de Limpieza de Texto ---
def limpiar_nombre(nombre):
    """
    Normaliza un nombre para mejorar la precisión de la comparación.
    - Convierte a minúsculas.
    - Elimina puntuación y sufijos comunes de empresas.
    - Elimina espacios extra.
    """
    nombre = str(nombre).lower()
    # Lista de sufijos y puntuación a eliminar. Puedes expandirla.
    sufijos_a_quitar = ['s.a. de c.v.', 's.a.', 's.l.', 's.c.', 'inc.', 'llc', ',', '.', '-', 'sa de cv']
    # Usamos expresiones regulares para eliminar sufijos solo si son palabras completas.
    # \b es un "word boundary" que asegura que no eliminemos partes de otras palabras.
    for sufijo in sufijos_a_quitar:
        nombre = re.sub(r'\b' + re.escape(sufijo) + r'\b', '', nombre)

    # Lista de palabras comunes (stop words) a ignorar
    stop_words = ['de', 'la', 'los', 'las', 'y', 'e', 'en', 'el', 'the', 'of', 'and', 'for']
    
    # Dividimos el nombre en palabras, filtramos las stop words y unimos de nuevo
    palabras = nombre.split()
    palabras_filtradas = [palabra for palabra in palabras if palabra not in stop_words]
    
    return " ".join(palabras_filtradas)


# --- Lógica de Comparación (adaptada de tu script) ---

def encontrar_mejor_coincidencia(nombre, lista_opciones, umbral, delta_umbral=10, use_delta_check=True):
    """
    Busca la mejor coincidencia para un nombre en una lista de opciones.
    aplicando un criterio de confianza (delta).
    """
    # Obtenemos las 2 mejores coincidencias para poder compararlas.
    mejores_coincidencias = process.extract(nombre, lista_opciones, scorer=fuzz.WRatio, limit=2)
    
    if not mejores_coincidencias:
        return None, None

    mejor_coincidencia = mejores_coincidencias[0]
    score1 = mejor_coincidencia[1]

    # 1. La mejor coincidencia debe superar el umbral principal.
    if score1 < umbral:
        return None, None

    # 2. Si hay una segunda coincidencia, la diferencia de puntuación debe ser significativa.
    if use_delta_check and len(mejores_coincidencias) > 1:
        segunda_coincidencia = mejores_coincidencias[1]
        score2 = segunda_coincidencia[1]
        if (score1 - score2) < delta_umbral:
            return None, None # Coincidencia ambigua, se descarta.
    
    # Si pasa todas las validaciones, es una coincidencia de alta confianza.
    return mejor_coincidencia[0], score1

def procesar_archivos_stream(df1, columna1, df2, columna2, columna_id, umbral, delta_umbral, request_id, use_delta_check, use_exclusive_matching, sort_by_specificity, use_secondary_search):
    """
    Función que procesa los DataFrames, compara y emite (yield) el progreso.
    """
    try:
        # Aseguramos que la columna de ID también sea string para evitar problemas
        df2[columna_id] = df2[columna_id].astype(str)

        # Guardamos los nombres originales para el reporte final
        df1_filtrado = df1[[columna1]].dropna()
        nombres_originales = df1_filtrado[columna1].astype(str).tolist()

        # --- PREPROCESAMIENTO ---
        # 1. Creamos una lista de tuplas (original, limpio)
        nombres_a_procesar = [(original, limpiar_nombre(original)) for original in nombres_originales]
        
        # 2. --- MEJORA OPCIONAL: Ordenar por especificidad (longitud del nombre limpio) ---
        if sort_by_specificity:
            nombres_a_procesar.sort(key=lambda x: len(x[1]), reverse=True)

        df2['nombre_limpio'] = df2[columna2].apply(limpiar_nombre)
        # --- CAMBIO: Usamos un conjunto para eliminaciones eficientes (O(1)) ---
        # Lo convertimos a lista dentro del bucle para compatibilidad con thefuzz.
        opciones_de_busqueda_limpias_set = set(df2['nombre_limpio'].unique())

        # --- OPTIMIZACIÓN ---
        # Creamos dos mapas para obtener el ID y el nombre original a partir del nombre limpio.
        # Usamos drop_duplicates para evitar problemas si hay nombres limpios repetidos.
        df2_sin_duplicados = df2.drop_duplicates(subset=['nombre_limpio'])
        mapa_limpio_a_id = pd.Series(df2_sin_duplicados[columna_id].values, index=df2_sin_duplicados['nombre_limpio']).to_dict()
        mapa_limpio_a_original = pd.Series(df2_sin_duplicados[columna2].astype(str).values, index=df2_sin_duplicados['nombre_limpio']).to_dict()

        resultados = []
        num_coincidencias = 0
        total_filas = len(nombres_a_procesar)

        for i, (nombre_original, nombre_limpio_a_buscar) in enumerate(nombres_a_procesar):
            # Emitir progreso
            progreso = int(((i + 1) / total_filas) * 100)
            data = json.dumps({'type': 'progress', 'value': progreso})
            yield f"data: {data}\n\n"

            fila_resultado = {
                'Nombre Original (Archivo 1)': nombre_original,
                'Mejor Coincidencia (Archivo 2)': 'No se encontró coincidencia',
                'Puntuación de Similitud': 0,
                'ID (Archivo 2)': 'N/A',
                'Método de Coincidencia': 'Ninguno'
            }

            # Convertimos el conjunto a lista en cada iteración. Es rápido y necesario para process.extract.
            opciones_disponibles = list(opciones_de_busqueda_limpias_set)

            # --- PASO 1: Búsqueda principal con WRatio sobre datos limpios ---
            # Se aplica el umbral principal y un "delta" de 10 para asegurar confianza.
            coincidencia_limpia, puntuacion = encontrar_mejor_coincidencia(nombre_limpio_a_buscar, opciones_disponibles, umbral, delta_umbral=delta_umbral, use_delta_check=use_delta_check)
            metodo = 'WRatio'

            # --- PASO 2: Búsqueda secundaria si la primera falla ---
            if use_secondary_search and not coincidencia_limpia:
                # Usamos partial_ratio que es bueno para encontrar subcadenas.
                # Usamos un umbral fijo y un poco más alto para evitar falsos positivos.
                umbral_parcial = 85
                # Buscamos en las opciones aún disponibles
                segundo_intento = process.extractOne(nombre_limpio_a_buscar, opciones_disponibles, scorer=fuzz.partial_ratio)
                if segundo_intento and segundo_intento[1] >= umbral_parcial:
                    coincidencia_limpia, puntuacion = segundo_intento
                    metodo = 'partial_ratio'

            # Si se encontró una coincidencia en cualquiera de los dos pasos
            if coincidencia_limpia:
                # Usamos los mapas para obtener el nombre original y el ID a partir de la coincidencia limpia
                nombre_original_encontrado = mapa_limpio_a_original.get(coincidencia_limpia, 'Original no encontrado')
                id_encontrado = mapa_limpio_a_id.get(coincidencia_limpia, 'ID no encontrado')

                fila_resultado['Mejor Coincidencia (Archivo 2)'] = nombre_original_encontrado
                fila_resultado['Puntuación de Similitud'] = puntuacion
                fila_resultado['ID (Archivo 2)'] = id_encontrado
                fila_resultado['Método de Coincidencia'] = metodo
                num_coincidencias += 1

                # --- MEJORA OPCIONAL: Eliminar la coincidencia encontrada del conjunto ---
                if use_exclusive_matching:
                    # Esto evita que se vuelva a usar en la siguiente iteración.
                    opciones_de_busqueda_limpias_set.discard(coincidencia_limpia)
            
            resultados.append(fila_resultado)

        # Al finalizar, emitir los resultados finales
        data_final = json.dumps({
            'type': 'done',
            'request_id': request_id, # Enviamos el ID único al cliente
            'resultados': resultados,
            'num_coincidencias': num_coincidencias
        })
        
        # Guardamos los resultados en la caché del servidor
        RESULTS_CACHE[request_id] = resultados

        yield f"data: {data_final}\n\n"

    except KeyError as e:
        error_data = json.dumps({'type': 'error', 'message': f"Error de Columna: La columna {e} no se encontró. Revisa los nombres."})
        yield f"data: {error_data}\n\n"
    except Exception as e:
        error_data = json.dumps({'type': 'error', 'message': f"Ocurrió un error inesperado: {e}"})
        yield f"data: {error_data}\n\n"


# --- Rutas de la Aplicación Web ---

@app.route('/')
def index():
    """ Muestra la página principal. """
    return render_template('index.html')

@app.route('/comparar', methods=['POST'])
def comparar():
    """
    Esta ruta ahora inicia el stream de procesamiento.
    Acepta POST para recibir los archivos y los datos del formulario.
    """
    form_data = request.form
    files = request.files

    # Validar que los archivos existen
    if 'archivo1' not in files or 'archivo2' not in files:
         error_data = json.dumps({'type': 'error', 'message': 'Faltan archivos. Asegúrate de subir ambos.'})
         return Response(f"data: {error_data}\n\n", mimetype='text/event-stream')

    try:
        # Leemos los archivos en memoria INMEDIATAMENTE, antes de que se cierre la petición.
        df1 = pd.read_excel(files['archivo1'])
        df2 = pd.read_excel(files['archivo2'])
    except Exception as e:
        error_data = json.dumps({'type': 'error', 'message': f"Error al leer uno de los archivos Excel: {e}"})
        return Response(f"data: {error_data}\n\n", mimetype='text/event-stream')

    # Generamos un ID único para esta solicitud de procesamiento
    request_id = str(uuid.uuid4())

    # Preparamos los argumentos para la función de streaming, pasando los DataFrames.
    args = {
        'columna1': form_data.get('columna1'),
        'columna2': form_data.get('columna2'),
        'columna_id': form_data.get('columna_id'),
        'umbral': int(form_data.get('umbral', 80)),
        'delta_umbral': int(form_data.get('delta_umbral', 10)),
        'request_id': request_id,
        'df1': df1,
        'df2': df2,
        'use_delta_check': 'use_delta_check' in form_data,
        'use_exclusive_matching': 'use_exclusive_matching' in form_data,
        'sort_by_specificity': 'sort_by_specificity' in form_data,
        'use_secondary_search': 'use_secondary_search' in form_data,
    }

    return Response(stream_with_context(procesar_archivos_stream(**args)), mimetype='text/event-stream')

@app.route('/descargar_excel') # Cambiado a GET
def descargar_excel():
    """
    Recibe los resultados en formato JSON desde un formulario y los devuelve como un archivo Excel.
    """
    request_id = request.args.get('id')
    if not request_id:
        return "Falta el ID de la solicitud.", 400

    # Obtenemos los resultados desde nuestra caché en memoria
    resultados_lista = RESULTS_CACHE.get(request_id)
    if not resultados_lista:
        return "Resultados no encontrados o expirados. Por favor, realiza la comparación de nuevo.", 404

    try:
        # Crear un DataFrame de pandas a partir de los resultados
        df_resultados = pd.DataFrame(resultados_lista)
        
        # Crear un buffer de bytes en memoria para el archivo Excel
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df_resultados.to_excel(writer, index=False, sheet_name='Resultados')
            
            # Opcional: Auto-ajustar el ancho de las columnas para mejor legibilidad
            worksheet = writer.sheets['Resultados']
            for idx, col in enumerate(df_resultados):
                series = df_resultados[col]
                max_len = max((series.astype(str).map(len).max(), len(str(series.name)))) + 2
                worksheet.set_column(idx, idx, max_len)

        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name='resultados_comparacion.xlsx'
        )
    except Exception as e:
        return f"Error al generar el archivo Excel: {e}", 500
    finally:
        # Limpiamos la caché para liberar memoria después de servir el archivo
        if request_id in RESULTS_CACHE:
            del RESULTS_CACHE[request_id]

# --- Ejecutar la Aplicación ---
# El siguiente bloque es para ejecutar la aplicación localmente para desarrollo.
# Las plataformas de producción como Render usan Gunicorn y no ejecutan este bloque.
# if __name__ == '__main__':
#     app.run(debug=True, host='0.0.0.0', port=5000)
