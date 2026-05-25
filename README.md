# Roboadvisor - Optimización de Carteras y Análisis Fundamental

Este proyecto proporciona un pipeline automatizado en Python para analizar acciones utilizando análisis fundamental y optimización de carteras según la teoría moderna de Markowitz. Está enfocado en identificar las mejores acciones de crecimiento a largo plazo por industria y luego encontrar la distribución óptima de pesos para maximizar el ratio de Sharpe o minimizar el riesgo.

## Arquitectura del Software

El código ha sido refactorizado y estructurado utilizando principios de la Programación Orientada a Objetos (POO), adhiriéndose al principio DRY (Don't Repeat Yourself). La arquitectura consta de las siguientes clases:

- **`Document`**: Encargada de leer y procesar la lista de tickers desde un archivo `.txt`.
- **`MarketData`**: Clase base que centraliza la descarga de datos históricos de precios (a través de `yfinance`) y el manejo de fechas, compartiendo esta funcionalidad de forma eficiente.
- **`Share`**: Hereda de `MarketData`. Extrae información fundamental, balances y estadísticas técnicas para una acción individual.
- **`Shares`**: Agrupa múltiples instancias de `Share`. Construye el DataFrame general, calcula el puntaje estratégico de cada acción y selecciona las ganadoras por industria.
- **`Portfolio`**: Hereda de `MarketData`. Representa una cartera de acciones (en este caso, las ganadoras). Descarga el histórico en lote y calcula métricas clave del portafolio (rendimientos, matriz de covarianza, riesgo). Proporciona métodos de minimización de funciones usando `scipy.optimize`.
- **`EfficientFrontier`**: Compone una instancia de `Portfolio`. Calcula múltiples portafolios a través de varios retornos objetivo, encontrando el Portafolio de Máximo Sharpe y el Portafolio de Mínimo Riesgo, para luego visualizarlos en la gráfica de la Frontera Eficiente.

## Sistema de Puntuación Estratégico

Para clasificar y encontrar las mejores opciones dentro de cada industria, se utiliza un puntaje (*Score*) calculado a partir de ratios fundamentales.

### Fórmula de Puntuación
La fórmula seleccionada para esta estrategia de crecimiento a largo plazo es:

```text
Puntaje = Margen Operacional / (PE * Ratio Deuda CP)
```

### Ratios Utilizados y Razón de Inclusión

1. **Margen Operacional (Operating Margin)**
   - **Descripción**: Se calcula como `EBITDA / Ventas Netas`. Este ratio indica la proporción de ingresos que queda después de pagar los costos variables de producción (salarios, materias primas). 
   - **Inclusión en la estrategia**: Representa la rentabilidad pura del negocio principal de la empresa. Al estar en el *numerador*, la estrategia busca empresas altamente eficientes que logren convertir sus ventas en beneficios reales, indicativo clave de las empresas con potencial de crecimiento sostenido.

2. **PE - Price to Earnings (PER actual)**
   - **Descripción**: Corresponde a `Precio de la acción / Ganancia por acción anual`. Indica cuántas veces están dispuestos a pagar los inversores hoy por cada dólar de beneficio generado por la empresa.
   - **Inclusión en la estrategia**: Se usa para saber si una acción está "barata" o "cara" según el mercado. Al estar en el *denominador*, buscamos empresas con un PE más bajo, castigando así acciones que podrían estar sobrevaloradas y asegurando que no estamos sobrepagando por el crecimiento.

3. **Ratio Deuda Corto Plazo (Ratio Deuda CP)**
   - **Descripción**: Calculado como `Pasivo Corriente / Patrimonio Neto`. Mide el nivel de endeudamiento que debe cubrirse en el corto plazo (menos de un año) con respecto al dinero total de los accionistas.
   - **Inclusión en la estrategia**: Mide el riesgo de liquidez y solvencia inmediata. Al ubicarse en el *denominador*, la fórmula penaliza significativamente a las empresas muy apalancadas, favoreciendo compañías con fuerte salud financiera para mitigar riesgos en periodos recesivos o de poco flujo de caja.

## Flujo de Ejecución Principal
Al ejecutar `analisis.py`, el sistema:
1. Lee los tickers objetivo a evaluar. El archivo `ticker_ipsa.txt` contiene los tickers de las empresas del IPSA. Por defecto se toma este archivo pero puede ser modificado.
2. Descarga la información fundamental y calcula los puntajes utilizando los ratios.
3. Elige al ganador de cada industria y filtra por defecto el Top 10 general.
4. Exporta las planillas en un Excel con los resultados del análisis.
5. Pasa automáticamente los ganadores de la industria a la clase `Portfolio` para calcular la Frontera Eficiente de Markowitz.
6. Genera la gráfica de la Frontera Eficiente de Markowitz y muestra una ponderación óptima sugerida.
