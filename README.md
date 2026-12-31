# RL-Project

*Readme Solamente Provisional*

## Explicación de los diferentes archivos .py
- **models.py** : contiene las clases de los distintos agentes (solamente QLearningAgent está actualizada)
- **tokentask.py** : contiene la clase Entorno que utilizan los agentes
- **finetune.py** : contiene una clase Gridsearch para la evaluación de un tipo de agente
- **interpolator.py** : contiene la clase donde se interpola la mu y sigma de las distribución normal a partir de la tabla que con los datos generados, según los parámetros de la función de recompensa.
- **generate_models.py** : donde se crean, aprenden y evaluan los 8192 agentes que utilizo
- **model_approximation.py** : donde se obtienen las aproximaciones de mu y sigma de la distribución normal que reducen el error con la distribución de tiempos de decisión del modelo
- **model_comparison.py** : donde se realizan las comparaciones de los tiempos de decisión de los modelos con menor error con los tiempos de decisión del mono
- **model_interpolator.py**: donde mediante interpolación se busca los modelos que menor error tengan con respecto al mono
- **plots.py** : contiene las funciones para dibujar diferentes gráficas mediante matplotlib.pyplot, que se utilizan en el resto de archivos .py
- **interpolation_matrix.py**: donde se crea un archivo con las matrices de mu y sigma obtenidas en *model_approximation.py* y las cuales se utiliza en *interpolator.py*
- **database.py** : donde se realiza la conexión con la Base de Datos que contiene las tablas de los estudios con los monos
- **env_info.py** : donde se obtienen las clases de los ensayos y las decisiones correctas de las evaluaciones que se realizan en *generate_models.py*
- Archivos que comienzan con test contienen algunas pruebas que realizo para un determinado .py
- Archivos que comienzan con plot crean gráficas

## Contenido generado
- La mayor parte del contenido que se ha generado a partir de los archivos .py de las carpeta source y que se utiliza también en algunos de estos archivos, se encuentra en el siguiente drive (solo accesible con cuentas de la Universitat de Barcelona) :
  
- [OneDrive](https://ubarcelona-my.sharepoint.com/:f:/g/personal/rortizca16_alumnes_ub_edu/cgpmTD05vUF4QbhhmN3DWZeGEgUDxAANzmMSepvc9gyhJVEgew)
