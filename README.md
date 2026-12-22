# Predicción de Demanda y Optimización de Inventario (MVP Comercial)

Solución en Python para **tiendas, restaurantes y farmacias** que estima la demanda diaria por producto (SKU) y calcula **stock de seguridad**, **punto de reorden (ROP)** y **pedido sugerido** para reducir quiebres de stock y merma.

## Propuesta de valor para el negocio local
- **Menos quiebres de stock:** alertas de reabastecimiento según tiempo de entrega del proveedor (*lead time*).
- **Menos capital inmovilizado:** evita compras a ojo en fines de semana, quincenas o festivos.
- **Implementación rápida:** funciona con exportaciones CSV de POS/ERP sin requerir infraestructura compleja.

## Estructura del repositorio
proyecto/
├── data/          # Dataset (o enlace a Kaggle) + calendario de festivos
├── notebooks/     # Jupyter Notebooks (EDA, modelado)
├── src/           # Scripts de Python (limpieza, modelos, inventario)
├── models/        # Modelos entrenados (.pkl)
├── requirements.txt
└── README.md

## Inicio rápido
```bash
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py
