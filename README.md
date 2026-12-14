# Clasificación de patologías en tomate

Comparación de una MLP y una CNN con un pipeline reproducible de aprendizaje profundo.

## Datos

PlantVillage, 10 clases de tomate y 16.011 imágenes. Split de 12.808 para entrenamiento, 1.601 para validación y 1.602 para test, con semilla 42.

**Origen:** [PlantVillage Dataset, versión 1 (Kaggle)](https://www.kaggle.com/datasets/emmarex/plantdisease/versions/1). Es la versión usada en la EP2. El dataset completo trae 15 clases; el proyecto usa las 10 de tomate de `class_names.json`. No se versiona en el repositorio por tamaño.

**Destino:** descomprimir en `data/PlantVillage/`, con una carpeta por clase. La estructura esperada es:

```text
data/
  split.csv
  class_names.json
  PlantVillage/
    Tomato_Bacterial_spot/
    Tomato_Early_blight/
    Tomato_Late_blight/
    ...
```

**Ruta de ejemplo:** `data/PlantVillage/Tomato_Bacterial_spot/00416648-be6e-4bd4-bc8d-82f43f8a7240___GCREC_Bact.Sp 3110.JPG`.

Esa ruta corresponde a la primera fila de `data/split.csv`:

`Tomato_Bacterial_spot/00416648-be6e-4bd4-bc8d-82f43f8a7240___GCREC_Bact.Sp 3110.JPG`

**Verificación:** desde la raíz del proyecto, antes de entrenar:

```bash
python3 - <<'PY'
import csv
from pathlib import Path

base = Path('data/PlantVillage')
with open('data/split.csv', newline='', encoding='utf-8') as archivo:
    rutas = [fila['filepath'] for fila in csv.DictReader(archivo)]

faltantes = [ruta for ruta in rutas if not (base / ruta).is_file()]
print(f'{len(rutas) - len(faltantes)}/{len(rutas)} imágenes encontradas')
if faltantes:
    print('Faltan:', faltantes[:5])
    raise SystemExit(1)
PY
```

Debe imprimir `16011/16011 imágenes encontradas`.

## Resultados

| Modelo | Accuracy | F1 macro | Parámetros |
|---|---:|---:|---:|
| CNN | 94,4% | 93,0% | 4.290.378 |
| MLP | 69,2% | 65,1% | 12.626.762 |

La CNN es el modelo recomendado. La brecha de 5,4 y 15,7 puntos corresponde a la mejor época, que es la que se guarda.

## Pipeline

Carga, EDA, preprocesamiento, aumento, MLP y CNN, entrenamiento, evaluación, auditoría y XAI. Ablación, screening y Random Search. El test se reserva para la evaluación final.

## Estructura

- `data/`: `split.csv`, `class_names.json` y `PlantVillage/` con las imágenes.
- `notebooks/`: notebook EP3.
- `models/`: métricas, experimentos e historiales. Los modelos entrenados están en el release `v2.0`.
- `images/`: figuras del notebook y del informe.

## Limitaciones

Imágenes de laboratorio, desbalance de clases, sin validación de campo, uso académico y no diagnóstico autónomo.
