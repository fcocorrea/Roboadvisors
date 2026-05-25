"""
Análisis de estrategias de inversión y optimización de carteras (Markowitz).

Este módulo descarga información y ratios de Yahoo Finance, 
calcula indicadores clave, genera un sistema de puntuación para 
seleccionar las mejores acciones por industria, optimiza el portafolio
resultante utilizando la Frontera Eficiente de Markowitz y genera
un reporte en PDF con las recomendaciones traducidas al español.
"""

import datetime
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as sc
import yfinance as yf
from fpdf import FPDF
from scipy.optimize import OptimizeResult
from deep_translator import GoogleTranslator


class Document:
    """Representa un documento de texto plano para lectura de datos."""

    def __init__(self, document_path: str) -> None:
        self.document_path: str = document_path

    def read_txt_file(self) -> List[str]:
        """Lee el archivo de texto y devuelve sus líneas limpias."""
        with open(self.document_path, "r", encoding="utf-8") as file:
            lines: List[str] = file.readlines()
        return [line.strip() for line in lines]


class MarketData:
    """Clase base para la descarga de datos históricos de mercado."""

    def __init__(self, tickers: List[str], horizon: int = 5) -> None:
        self.tickers: List[str] = tickers
        self.horizon: int = horizon

    def date_range(self) -> Tuple[datetime.date, datetime.date]:
        """Rango de fechas donde se valoriza un activo."""
        today: datetime.date = datetime.date.today()
        start_date: datetime.date = today - datetime.timedelta(days=365 * self.horizon)
        return start_date, today

    def historical_price(self) -> pd.DataFrame:
        """Precio histórico de cierre de los activos."""
        start_date, end_date = self.date_range()
        try:
            df_assets: pd.DataFrame = yf.download(
                " ".join(self.tickers), start=start_date, end=end_date
            )
            
            if df_assets.empty:
                return pd.DataFrame()
                
            header_levels: int = df_assets.columns.nlevels
            if "Close" in df_assets:
                df_close: pd.DataFrame = df_assets[["Close"]].copy()
                if header_levels > 1:
                    df_close.columns = df_close.columns.droplevel(0)
                else:
                    df_close = df_close.rename(columns={"Close": self.tickers[0]})
                return df_close
            return pd.DataFrame()
        except Exception as e:
            print(f"Error descargando datos históricos: {e}")
            return pd.DataFrame()


class Share(MarketData):
    """Representa una acción individual."""

    def __init__(
        self,
        ticker: str,
        horizon: int = 5,
        preloaded_prices: Optional[pd.Series] = None
        ) -> None:
        super().__init__(tickers=[ticker], horizon=horizon)
        self.ticker: str = ticker
        self.ticker_obj: yf.Ticker = yf.Ticker(self.ticker)
        self._preloaded_prices: Optional[pd.Series] = preloaded_prices

    def moving_averages(self) -> Dict[str, float]:
        """Calcula la relación entre la media móvil de 50 y 200 días."""
        if self._preloaded_prices is not None:
            prices: pd.Series = self._preloaded_prices.dropna()
        else:
            prices_df: pd.DataFrame = self.historical_price()
            if prices_df.empty:
                return {"CP/LP": np.nan}
            prices = prices_df.iloc[:, 0]

        if prices.empty or len(prices) < 200:
            return {"CP/LP": np.nan}

        mv_50: float = float(prices.tail(50).mean())
        mv_200: float = float(prices.tail(200).mean())

        ratio: float = mv_50 / mv_200 if mv_200 else np.nan
        return {"CP/LP": ratio}

    def get_debt_ratios(self) -> Dict[str, float]:
        """Calcula los ratios de endeudamiento a partir del balance."""
        try:
            balance_sheet: pd.DataFrame = self.ticker_obj.quarterly_balance_sheet
            if balance_sheet.empty:
                return {"ratio deuda": np.nan, "ratio deuda CP": np.nan, "ratio deuda LP": np.nan}
                
            last_period_balance: pd.Series = balance_sheet.iloc[:, 0]
            index: pd.Index = last_period_balance.index
            
            cl: str = "Current Liabilities"
            ncl: str = "Total Non Current Liabilities Net Minority Interest"
            pat: str = "Total Equity Gross Minority Interest"
            lt: str = "Long Term Debt And Capital Lease Obligation"
            td: str = "Total Liabilities Net Minority Interest"
            
            if cl in index:
                current_liabilities: float = last_period_balance.get(cl, 0.0)
                not_current_liabilities: float = last_period_balance.get(ncl, 0.0)
                total_debt: float = current_liabilities + not_current_liabilities
            else:
                total_debt: float = last_period_balance.get(td, 0.0)
                not_current_liabilities: float = last_period_balance.get(lt, 0.0)
                current_liabilities: float = total_debt - not_current_liabilities
                
            total_equity: float = last_period_balance.get(pat, np.nan)
            
            if pd.isna(total_equity) or total_equity == 0:
                return {"ratio deuda": np.nan, "ratio deuda CP": np.nan, "ratio deuda LP": np.nan}
                
            return {
                "ratio deuda": total_debt / total_equity,
                "ratio deuda CP": current_liabilities / total_equity,
                "ratio deuda LP": not_current_liabilities / total_equity
            }
        except Exception as e:
            print(f"Aviso: No se pudo obtener el balance para {self.ticker} ({e})")
            return {"ratio deuda": np.nan, "ratio deuda CP": np.nan, "ratio deuda LP": np.nan}

    def get_info(self, filter_keys: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
        """Obtiene información general y ratios de Yahoo Finance."""
        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                ticket_info: Dict[str, Any] = self.ticker_obj.info
                if filter_keys:
                    ticket_info = {k: v for k, v in ticket_info.items() if k in filter_keys}
                return ticket_info
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Error 429 para {self.ticker} (intento {attempt + 1}). Reintentando en {2 ** attempt}s...")
                    time.sleep(2 ** attempt)
                else:
                    print(f"Fallo definitivo al obtener info para {self.ticker}: {e}")
                    return {}
        return {}

    def collect_info(self, filter_keys: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
        """Agrupa información fundamental, ratios y señales técnicas."""
        info: Dict[str, Any] = self.get_info(filter_keys)
        name: str = info.get("shortName", self.ticker)
        print(f"Recolectando información de: {name}")
        return {**info, **self.get_debt_ratios(), **self.moving_averages()}


class Shares:
    """Agrupa múltiples acciones para analizarlas y puntuarlas en conjunto."""

    def __init__(self, tickers: List[str], horizon: int = 5) -> None:
        self.tickers: List[str] = tickers
        self.horizon: int = horizon

    def _bulk_download_prices(self) -> pd.DataFrame:
        """Descarga masiva de los precios históricos."""
        bulk_market_data: MarketData = MarketData(
            tickers=self.tickers, horizon=self.horizon
        )
        return bulk_market_data.historical_price()

    def shares_info(self, keys: Tuple[str, ...], new_keys: Tuple[str, ...]) -> pd.DataFrame:
        """Extrae y compila información de todas las acciones en un DataFrame."""
        import time

        bulk_prices: pd.DataFrame = self._bulk_download_prices()
        print(f"Descarga masiva completada: {bulk_prices.shape[1]} series de precios.")

        all_ticker_info: List[Dict[str, Any]] = []
        for ticker in self.tickers:
            preloaded: Optional[pd.Series] = (
                bulk_prices[ticker] if ticker in bulk_prices.columns else None
            )
            share: Share = Share(
                ticker, horizon=self.horizon, preloaded_prices=preloaded
            )
            all_ticker_info.append(share.collect_info(keys))
            time.sleep(5)

        shares_df: pd.DataFrame = pd.DataFrame(all_ticker_info)
        shares_df = shares_df.rename(columns=dict(zip(keys, new_keys)))

        existing_keys: List[str] = [k for k in new_keys if k in shares_df.columns]
        shares_df = shares_df.loc[:, existing_keys]

        if "Industria" in shares_df.columns:
            shares_df = shares_df.sort_values(by="Industria")

        return self.calculate_adj_roe(shares_df)

    def calculate_adj_roe(self, shares_df: pd.DataFrame) -> pd.DataFrame:
        """Calcula el ROE Ajustado."""
        if "ROE" in shares_df.columns and "Valor Empresa" in shares_df.columns:
            shares_df["ROE Ajustado"] = shares_df["ROE"] / shares_df["Valor Empresa"]
        return shares_df

    def set_score(self, shares_df: pd.DataFrame) -> pd.DataFrame:
        """Calcula el puntaje de la estrategia."""
        required_cols: List[str] = ["Margen Operacional", "PE", "Ratio Deuda CP"]
        if all(col in shares_df.columns for col in required_cols):
            shares_df["Puntaje"] = shares_df["Margen Operacional"] / (shares_df["PE"] * shares_df["Ratio Deuda CP"])
        return shares_df

    def winners_per_industry(self, shares_df: pd.DataFrame) -> pd.DataFrame:
        """Selecciona la acción con mayor puntaje por industria arrastrando la descripción."""
        if "Industria" not in shares_df.columns or "Puntaje" not in shares_df.columns:
            return pd.DataFrame()
            
        cols_to_keep = ["Simbolo", "Nombre", "Industria", "Puntaje", "Descripción"]
        existing_cols = [col for col in cols_to_keep if col in shares_df.columns]
        
        df: pd.DataFrame = shares_df.loc[:, existing_cols]
        df = df.dropna(subset=["Industria", "Puntaje"])
        
        idx: pd.Series = df.groupby("Industria")["Puntaje"].idxmax()
        return df.loc[idx].reset_index(drop=True)

    def top_n_scores(self, shares_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        """Toma las N mejores puntuaciones generales."""
        required_cols: List[str] = ["Simbolo", "Nombre", "Industria", "Puntaje"]
        if not all(col in shares_df.columns for col in required_cols):
            return pd.DataFrame()
            
        df: pd.DataFrame = shares_df.loc[:, required_cols].dropna(subset=["Puntaje"])
        return df.nlargest(n, "Puntaje").reset_index(drop=True)


class Portfolio(MarketData):
    """Representa un portafolio de activos para optimización."""

    def __init__(self, tickers: List[str], horizon: int, risk_free_rate: float) -> None:
        super().__init__(tickers=tickers, horizon=horizon)
        self.risk_free_rate: float = risk_free_rate
        self.asset_prices: pd.DataFrame = self.historical_price().dropna()
        self.returns: pd.DataFrame = self.asset_prices.pct_change().dropna()
        self.cov_matrix: pd.DataFrame = self.returns.cov()
        self.mean_return: pd.Series = self.returns.mean()

    def portfolio_return(self, weights: np.ndarray) -> float:
        return float(np.sum(self.mean_return * weights) * 252)

    def portfolio_risk(self, weights: np.ndarray) -> float:
        return float(np.sqrt(np.dot(weights, np.dot(self.cov_matrix, weights))) * np.sqrt(252))

    def negative_sharpe_rate(self, weights: np.ndarray) -> float:
        port_risk: float = self.portfolio_risk(weights)
        if port_risk == 0:
            return 0.0
        return - (self.portfolio_return(weights) - self.risk_free_rate) / port_risk

    def optimize(
        self, 
        objective_function: Any, 
        target_return: Optional[float] = None, 
        bound: Tuple[float, float] = (0.0, 1.0)
    ) -> OptimizeResult:
        num_assets: int = len(self.mean_return)
        bounds: Tuple[Tuple[float, float], ...] = tuple(bound for _ in range(num_assets))
        constraints: List[Dict[str, Any]] = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
        
        if target_return is not None:
            constraints.append({'type': 'eq', 'fun': lambda x: self.portfolio_return(x) - target_return})
            
        initial_weights: List[float] = [1.0 / num_assets] * num_assets
        return sc.minimize(
            objective_function, initial_weights,
            method='SLSQP', bounds=bounds, constraints=constraints
        )


class EfficientFrontier:
    """Calcula y grafica la Frontera Eficiente de Markowitz."""

    def __init__(self, portfolio: Portfolio, number_of_portfolios: int) -> None:
        self.portfolio: Portfolio = portfolio
        self.number_of_portfolios: int = number_of_portfolios
        
        self.efficient_risks: List[float] = []
        self.efficient_returns: List[float] = []
        self.optimized_weights: List[Dict[str, float]] = []
        
        self._calculate_efficient_portfolios()
        
        self.min_risk_return: float = self.portfolio.portfolio_return(self.min_risk_opt.x)
        self.min_risk_risk: float = self.portfolio.portfolio_risk(self.min_risk_opt.x)
        
        self.max_sr_return: float = self.portfolio.portfolio_return(self.max_sharpe_opt.x)
        self.max_sr_risk: float = self.portfolio.portfolio_risk(self.max_sharpe_opt.x)

    def _calculate_efficient_portfolios(self) -> None:
        self.max_sharpe_opt: OptimizeResult = self.portfolio.optimize(self.portfolio.negative_sharpe_rate)
        self.min_risk_opt: OptimizeResult = self.portfolio.optimize(self.portfolio.portfolio_risk)
        
        target_returns: np.ndarray = np.linspace(
            self.portfolio.portfolio_return(self.min_risk_opt.x), 
            self.portfolio.portfolio_return(self.max_sharpe_opt.x), 
            self.number_of_portfolios
        )
        
        for target in target_returns:
            opt_port: OptimizeResult = self.portfolio.optimize(self.portfolio.portfolio_risk, target)
            weights: np.ndarray = opt_port.x
            
            self.efficient_risks.append(self.portfolio.portfolio_risk(weights))
            self.efficient_returns.append(self.portfolio.portfolio_return(weights))
            
            self.optimized_weights.append({
                asset: weight for asset, weight in zip(self.portfolio.tickers, weights)
            })

    def efficient_frontier_keypoints_df(self) -> pd.DataFrame:
        max_sr_row: List[float] = list(self.max_sharpe_opt.x) + [self.max_sr_return, self.max_sr_risk]
        min_risk_row: List[float] = list(self.min_risk_opt.x) + [self.min_risk_return, self.min_risk_risk]
        
        columns: List[str] = self.portfolio.tickers + ['Retorno', 'Riesgo']
        df: pd.DataFrame = pd.DataFrame([max_sr_row, min_risk_row], columns=columns)
        
        df = df.mul(100).round(2).drop_duplicates()
        df['Optimización'] = ['Max Sharpe', 'Min Riesgo']
        return df

    def plot_efficient_portfolios(self, save_path: Optional[str] = None) -> None:
        """Grafica la frontera eficiente y opcionalmente la guarda."""
        plt.style.use('ggplot')
        plt.figure(figsize=(10, 6))        
        plt.scatter(self.efficient_risks, self.efficient_returns, c='orange', s=10, label='Portafolio')        
        
        frontier: List[Tuple[float, float]] = [
            (risk, ret) for risk, ret in zip(self.efficient_risks, self.efficient_returns)
            if ret >= self.min_risk_return
        ]
        if frontier:
            risks, rets = zip(*frontier)
            plt.plot(risks, rets, linestyle='dashed', color='black', label='Frontera Eficiente', linewidth=3.0)
            
        mean_ret: pd.Series = self.portfolio.returns.mean() * 252
        std_ret: pd.Series = self.portfolio.returns.std() * np.sqrt(252)
        for asset in self.portfolio.tickers:
            if asset in std_ret and asset in mean_ret:
                plt.scatter(std_ret[asset], mean_ret[asset], color='blue')
                plt.annotate(asset, (std_ret[asset], mean_ret[asset]), textcoords="offset points", xytext=(0, 10), ha='center')
                
        plt.scatter(self.min_risk_risk, self.min_risk_return, color='green', marker='*', s=200, label='Min Riesgo')
        plt.scatter(self.max_sr_risk, self.max_sr_return, color='red', marker='*', s=200, label='Max Sharpe')
        
        plt.title("Frontera Eficiente")
        plt.xlabel("Volatilidad anualizada")
        plt.ylabel("Rendimiento anualizado")
        plt.legend(loc='lower right')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        else:
            plt.show()
        plt.close()


class PDFReport(FPDF):
    """Plantilla base para el reporte en PDF."""
    def header(self) -> None:
        self.set_font("helvetica", "B", 16)
        self.cell(0, 10, "Reporte Cuantitativo - Optimización de Cartera (Markowitz)", new_x="LMARGIN", new_y="NEXT", align="C")
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Página {self.page_no()}", align="C")

def generate_pdf_report(
    top_stocks_df: pd.DataFrame, 
    optimized_weights: Dict[str, float], 
    plot_path: str, 
    output_filename: str
) -> None:
    """Genera un reporte PDF con el Top diversificado y descripciones traducidas."""
    pdf = PDFReport()
    pdf.add_page()
    
    pdf.set_font("helvetica", "", 11)
    intro_text = (
        "El presente reporte detalla la recomendación de las acciones con mayor "
        "puntuación fundamental, seleccionadas de industrias distintas para garantizar "
        "una diversificación estructural. Los pesos asignados corresponden al Portafolio "
        "de Máximo Ratio de Sharpe en la Frontera Eficiente."
    )
    pdf.multi_cell(0, 7, intro_text)
    pdf.ln(8)
    
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 10, "Acciones Recomendadas y Distribución Óptima", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    
    for _, row in top_stocks_df.iterrows():
        ticker = row.get("Simbolo", "N/A")
        name = row.get("Nombre", ticker)
        industry = row.get("Industria", "N/A")
        score = row.get("Puntaje", 0.0)
        desc = str(row.get("Descripción", "Descripción no disponible para este activo."))
        
        # --- TRADUCCIÓN AUTOMÁTICA ---
        if desc and desc != "Descripción no disponible para este activo.":
            try:
                print(f"Traduciendo descripción para {ticker}...")
                desc = GoogleTranslator(source='en', target='es').translate(desc)
            except Exception as e:
                print(f"Aviso: No se pudo traducir la descripción de {ticker}: {e}")
                
        # Truncamos DESPUÉS de traducir para evitar cortar frases a la mitad antes del traductor
        if len(desc) > 350:
            desc = desc[:347] + "..."
            
        weight = optimized_weights.get(ticker, 0.0) * 100
        
        pdf.set_font("helvetica", "B", 11)
        pdf.cell(0, 8, f"{name} ({ticker}) - {industry}", new_x="LMARGIN", new_y="NEXT")
        
        pdf.set_font("helvetica", "I", 10)
        pdf.cell(0, 6, f"Puntaje Fundamental: {score:.2f} | Peso Asignado (Max Sharpe): {weight:.2f}%", new_x="LMARGIN", new_y="NEXT")
        
        pdf.set_font("helvetica", "", 10)
        pdf.multi_cell(0, 5, f"Resumen: {desc}")
        pdf.ln(5)
        
    pdf.add_page()
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 10, "Análisis de Riesgo/Retorno (Frontera Eficiente)", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(5)
    
    if os.path.exists(plot_path):
        pdf.image(plot_path, x=15, w=180)
        
    pdf.output(output_filename)


if __name__ == "__main__":
    FILENAME: str = "ticker_ipsa.txt"
    try:
        print(f"Iniciando análisis y optimización para: {FILENAME}")
        document: Document = Document(FILENAME)
        ipsa_tickers: List[str] = document.read_txt_file()
        market_name: str = FILENAME.split("_")[1].split(".")[0]

        GENERAL_INFO: Tuple[str, ...] = (
            "shortName", "symbol", "industry", "marketCap", 
            "enterpriseValue", "floatShares", "recommendationMean",
            "longBusinessSummary"
        )
        NAME_RATIOS: Tuple[str, ...] = (
            "priceToBook", "operatingMargins", "dividendYield", 
            "payoutRatio", "trailingPE", "forwardPE", "beta", 
            "returnOnEquity", "returnOnAssets", "ratio deuda", 
            "ratio deuda CP", "ratio deuda LP", "CP/LP"
        )
        
        ALL_DATA: Tuple[str, ...] = GENERAL_INFO + NAME_RATIOS
        
        GENERAL_INFO_NEW_NAMES: Tuple[str, ...] = (
            "Nombre", "Simbolo", "Industria", "Market Cap", 
            "Valor Empresa", "Acciones Flotantes", "Recomendación Promedio",
            "Descripción"
        )
        NAME_RATIOS_NEW_NAMES: Tuple[str, ...] = (
            "Ratio Libro", "Margen Operacional", "Dividend Yield", 
            "Dividend Payout Ratio", "PE", "PE Futuro", "Beta", 
            "ROE", "ROA", "Ratio Deuda", "Ratio Deuda CP", 
            "Ratio Deuda LP", "CP/LP"
        )
        
        ALL_DATA_NEW_NAMES: Tuple[str, ...] = GENERAL_INFO_NEW_NAMES + NAME_RATIOS_NEW_NAMES
        
        # 1. Análisis Fundamental
        main_shares: Shares = Shares(ipsa_tickers)
        results_df: pd.DataFrame = main_shares.shares_info(ALL_DATA, ALL_DATA_NEW_NAMES)
        results_df = main_shares.set_score(results_df)
        
        best_results: pd.DataFrame = main_shares.winners_per_industry(results_df)
        top_10_results: pd.DataFrame = main_shares.top_n_scores(results_df, n=10)
        
        # 2. Selección del Top 5 diversificado y Optimización
        top_5_diversified = best_results.nlargest(5, "Puntaje")
        ganadoras_tickers: List[str] = top_5_diversified["Simbolo"].dropna().tolist()
        
        if ganadoras_tickers:
            print(f"\nOptimizando portafolio con el Top 5 diversificado: {ganadoras_tickers}")
            portfolio: Portfolio = Portfolio(tickers=ganadoras_tickers, horizon=5, risk_free_rate=0.02)
            ef: EfficientFrontier = EfficientFrontier(portfolio=portfolio, number_of_portfolios=100)
            
            # Extraer pesos del portafolio de Máximo Sharpe
            max_sharpe_weights = {
                ticker: weight for ticker, weight in zip(ef.portfolio.tickers, ef.max_sharpe_opt.x)
            }
            
            # Exportar pesos óptimos a Excel
            keypoints_df: pd.DataFrame = ef.efficient_frontier_keypoints_df()
            keypoints_df.to_excel(f"portafolio_optimo_{market_name}.xlsx", index=False)
            print("\nPesos óptimos calculados:")
            print(keypoints_df)
            
            # Guardar gráfica de Frontera Eficiente
            plot_file = f"frontera_eficiente_{market_name}.png"
            ef.plot_efficient_portfolios(save_path=plot_file)
            
            # Generar el reporte PDF
            pdf_file = f"Reporte_Recomendacion_{market_name}.pdf"
            print(f"\nGenerando reporte en PDF: {pdf_file}")
            generate_pdf_report(top_5_diversified, max_sharpe_weights, plot_file, pdf_file)
            
        else:
            print("No se encontraron acciones suficientes para optimizar.")
            
        # Exportaciones finales (Excel)
        results_df.to_excel(f"acciones_{market_name}.xlsx", index=False)
        best_results.to_excel(f"mejores_por_industria_{market_name}.xlsx", index=False)
        top_10_results.to_excel(f"top_10_puntuaciones_{market_name}.xlsx", index=False)
        
        print(f"\nProceso finalizado correctamente. Archivos exportados con el sufijo '{market_name}'.")
        
    except FileNotFoundError:
        print(f"Error: El archivo {FILENAME} no fue encontrado.")
    except Exception as e:
        print(f"Error inesperado durante el procesamiento: {e}")