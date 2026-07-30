# Predicción de Incumplimiento de Credito 💳

![Predicción del abandono de clientes](images/raw/Portada-abandono-clientes.png)

Clasificación del incumplimiento de pago de clientes de tarjetas de crédito utilizando el [conjunto de datos de la UCI](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) y técnicas de aprendizaje automático.

## Descripción General del Proyecto

# Nombre del Proyecto

Breve descripción del problema y del objetivo del proyecto.

## Contenidos 📖
1. [**Requisitos**](#1)
2. [**Instalación y uso**](#2)
3. [**Variables**](#3)
4. [**Funcionamiento del script**](#4)
5. [**Resultado**](#5)
6. [**Conclusiones**](#6)

## 1. Requisitos ⚙️ <a id='1'></a>
Para ejecutar este proyecto únicamente se requiere:
<p align="left">
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/vscode/vscode-original.svg" alt="vscode" width="45" height="45"/>
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pandas/pandas-original-wordmark.svg" alt="pandas" width="45" height="45"/>
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/numpy/numpy-original.svg" alt="numpy" width="45" height="45"/>
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" alt="python" width="45" height="45"/>
<img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/jupyter/jupyter-original-wordmark.svg" alt="jupyter" width="45" height="45"/>
</p>

- Python
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn

## 2. Instalación y uso 🚀 <a id='2'></a>

### 2.1. Clonar el repositorio

1. Abrir una terminal o línea de comandos Git Bash.

2. Ejecutar el siguiente comando para clonar el repositorio en tu máquina local:
```bash
git clone https://github.com/CarloEduardo/06-Prediccion-de-Incumplimiento-de-Credito.git
```

3. Establecer como directorio de trabajo la carpeta clonada.
```
cd \E:\07. GitHub\06-Prediccion-de-Incumplimiento-de-Credito\
```

### 2.2. Uso :monocle_face:

1. Abrir el archivo 
```bash
Prediccion-de-Incumplimiento-de-Credito.ipynb
```

2. Instalar las bibliotecas requeridas. Estas se encuentran especificadas en el archivo `requirements.txt`.
```python
import sys
!"{sys.executable}" -m pip install pandas numpy scipy matplotlib seaborn scikit-learn imbalanced-learn pydotplus graphviz
```

### 2.3. Estructura del proyecto
```text
├── data/
├── notebooks/
├── images/
├── models/
├── src/
├── requirements.txt
└── README.md
```


## 3. Variables :floppy_disk:<a id="3"></a>

**Descripción de variables de las bases de datos**
| **Grupo de Variables** | **Nombre de la Variable** | **Descripción** | **Tipo de Dato** |
|---------------------------|---------------------------|-----------------|------------------|
| Información personal del cliente | `LIMIT_BAL` | Monto de la línea de crédito otorgada (en dólares taiwaneses), incluyendo el crédito individual y el crédito suplementario familiar. | Numérico (entero) |
| Información personal del cliente | `SEX` | Sexo del cliente (1 = Hombre, 2 = Mujer). | Categórico |
| Información personal del cliente | `EDUCATION` | Nivel educativo (1 = Posgrado, 2 = Universidad, 3 = Secundaria, 4 = Otros). | Categórico |
| Información personal del cliente | `MARRIAGE` | Estado civil (1 = Casado, 2 = Soltero, 3 = Otros). | Categórico |
| Información personal del cliente | `AGE` | Edad del cliente, expresada en años. | Numérico (entero) |
| Historial de pagos | `PAY_1` | Estado de pago en septiembre de 2005. | Categórico |
| Historial de pagos | `PAY_2` | Estado de pago en agosto de 2005. | Categórico |
| Historial de pagos | `PAY_3` | Estado de pago en julio de 2005. | Categórico |
| Historial de pagos | `PAY_4` | Estado de pago en junio de 2005. | Categórico |
| Historial de pagos | `PAY_5` | Estado de pago en mayo de 2005.  | Categórico |
| Historial de pagos | `PAY_6` | Estado de pago en abril de 2005. | Categórico |
| Estado de cuenta mensual | `BILL_AMT1` | Estado de cuenta de septiembre de 2005. | Numérico (entero) |
| Estado de cuenta mensual | `BILL_AMT2` | Estado de cuenta de agosto de 2005. | Numérico (entero) |
| Estado de cuenta mensual | `BILL_AMT3` | Estado de cuenta de julio de 2005. | Numérico (entero) |
| Estado de cuenta mensual | `BILL_AMT4` | Estado de cuenta de junio de 2005. | Numérico (entero) |
| Estado de cuenta mensual | `BILL_AMT5` | Estado de cuenta de mayo de 2005. | Numérico (entero) |
| Estado de cuenta mensual | `BILL_AMT6` | Estado de cuenta de abril de 2005. | Numérico (entero) |
| Pagos realizados | `PAY_AMT1` | Pago realizado en septiembre de 2005. | Numérico (entero) |
| Pagos realizados | `PAY_AMT2` | Pago realizado en agosto de 2005. | Numérico (entero) |
| Pagos realizados | `PAY_AMT3` | Pago realizado en julio de 2005. | Numérico (entero) |
| Pagos realizados | `PAY_AMT4` | Pago realizado en junio de 2005. | Numérico (entero) |
| Pagos realizados | `PAY_AMT5` | Pago realizado en mayo de 2005. | Numérico (entero) |
| Pagos realizados | `PAY_AMT6` | Pago realizado en abril de 2005. | Numérico (entero) |

La escala utilizada para las variables `Historial de pagos`:
- **-1:** Pago realizado puntualmente.
- **1:** Retraso de un mes.
- **2:** Retraso de dos meses.
- ...
- **8:** Retraso de ocho meses.
- **9:** Retraso de nueve meses o más.

## 4. Funcionamiento del script <a id="4"></a>

El script realiza automáticamente las siguientes tareas:

- Extraer datos de múltiples fuentes, incluyendo una base de datos remota en SQL Server.

- Formular la hipótesis y definir las preguntas analíticas que se buscarán responder.

- Realizar el preprocesamiento y la limpieza de los datos, así como el Análisis Exploratorio de Datos (EDA), incluyendo análisis univariado, bivariado y multivariado.

- Responder las preguntas analíticas mediante visualizaciones.

- Desarrollar y desplegar visualizaciones interactivas en Power BI.

- Balancear el conjunto de datos utilizando el algoritmo **SMOTE** para sobremuestreo (*oversampling*).

- Realizar ingeniería de características (*Feature Engineering*) y escalamiento de variables.

- Entrenar y evaluar modelos de aprendizaje automático.

- Optimizar los modelos mediante el ajuste de hiperparámetros (*Hyperparameter Tuning*).

- Realizar pruebas de predicción e implementar mejoras en el modelo.

- Presentar las conclusiones y documentar el proyecto mediante la elaboración de un artículo o informe técnico.

## 5. Resultado :bar_chart:<a id="5"></a>

<table>
    <tr>
        <th> Precisión de los Modelos Entrenados </th>
    </tr>
    <tr>
        <td><img src="images\processed\results.png"/></td>
    </tr>
</table>


El siguiente gráfico de barras presenta un resumen de los resultados obtenidos durante la fase de entrenamiento y validación, en la que todos los algoritmos fueron entrenados utilizando sus mejores hiperparámetros (es decir, aquellos que maximizan el **F1-score** para la clase positiva), empleando ambas técnicas propuestas para abordar el problema del desbalance de clases.

![](https://github.com/MatteoM95/Default-of-Credit-Card-Clients-Dataset-Analisys/blob/main/images/results.png)

_Comparación del F1-score entre diferentes algoritmos_

### Discusión

* La **Regresión Logística** y las **Máquinas de Vectores de Soporte (Support Vector Machines, SVM)** mantienen el mismo rendimiento independientemente de la técnica utilizada para tratar el desbalance de clases. En cambio, esto no ocurre con **Random Forest**, probablemente porque los árboles de decisión requieren una gran cantidad de datos para lograr un buen desempeño, mientras que la técnica de submuestreo (*undersampling*) reduce la cantidad de datos disponibles para el entrenamiento.
* En términos generales, las técnicas de **sobremuestreo (*oversampling*)** obtienen un rendimiento ligeramente superior al de las técnicas de **submuestreo (*undersampling*)**.
* La **clase positiva** es la más difícil de clasificar y ninguno de los modelos seleccionados parece ser capaz de capturar completamente la complejidad del problema.
* De forma empírica, se observó que el **submuestreo (*undersampling*)** requiere, en general, más tiempo de procesamiento que el **sobremuestreo (*oversampling*)** durante la etapa de preprocesamiento. Esto probablemente se deba a que el primero ejecuta el algoritmo **k-means** sobre todo el conjunto de datos para calcular los centroides.

Todos los algoritmos mencionados anteriormente fueron entrenados y optimizados mediante una técnica de **validación cruzada k-fold** utilizando el conjunto de entrenamiento. Las configuraciones de hiperparámetros que obtuvieron el mejor desempeño durante esta etapa fueron seleccionadas para reconstruir los modelos y evaluarlos posteriormente sobre el conjunto de prueba.

Finalmente, en la siguiente tabla se comparan los resultados obtenidos por todos los clasificadores (utilizando su mejor configuración de hiperparámetros) tanto en el conjunto de validación como en el conjunto de prueba. Como puede observarse, las métricas obtenidas en el conjunto de prueba son muy similares a las alcanzadas durante la fase de validación.

| Algorithm | Validation Accuracy | Validation F1-score | Test Accuracy | Test F1-score |
| --- | --- | --- | --- | --- |
| LR + PCA | 0.75 | 0.45 | 0.73 | 0.44 |
| LR + PCA + OS | 0.81 | 0.50 | 0.81 | 0.51 |
| LR + PCA + US | 0.77 | 0.51 | 0.77 | 0.51 |
| RF + PCA | 0.74 | 0.47 | 0.74 | 0.47 |
| RF + PCA + OS | 0.75 | 0.46 | 0.75 | 0.48 |
| RF + PCA + US | 0.47 | 0.38 | 0.47 | 0.37 |
| SVM + PCA | 0.77 | 0.52 | 0.78 | 0.52 |
| SVM + PCA + OS | 0.78 | **0.53** | 0.78 | 0.52 |
| SVM + PCA + US | 0.77 | 0.51 | 0.77 | 0.51 |

_LR: Logistic Regression, RF: Random Forest, SVM: Support Vector Machines,  
OS: Oversampling (SMOTE), US: Undersampling (Cluster Centroids)_

_**Nota:** Las métricas obtenidas sobre el conjunto de prueba nunca deben utilizarse como información adicional para modificar el proceso de entrenamiento del modelo. Su único propósito es realizar una evaluación final e imparcial de su desempeño._

## Licencia
Este proyecto está licenciado bajo la Licencia MIT. Consulta el archivo [LICENSE](/LICENSE) para más detalles.

## Autor 👨‍💻
**Carlos Eduardo Torres García**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/carlo4-eduardo-torres-garcia/)
[![X Twitter](https://img.shields.io/badge/Twitter-000000?style=flat&logo=x&logoColor=white)](https://x.com/Carlo4_Eduardo)

[**⬆ Volver al inicio**](#a)