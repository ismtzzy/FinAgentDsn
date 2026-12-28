from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from .ch03_memory import CHAT_INSTRUCTIONS, chat


import math
from langchain_core.tools import tool

@tool
def portfolio_return(weights: list[float], returns: list[float]) -> dict:
    """按给定权重和同一期收益率计算组合收益；不预测收益。
    收益率用小数，例如0.02表示2%；权重非负且加总为1。
    """
    if not weights or len(weights) != len(returns):
        return {"success": False, "error": "权重与收益必须等长且非空"}
    if not all(math.isfinite(x) for x in weights + returns):
        return {"success": False, "error": "输入必须为有限数值"}
    if min(weights) < 0 or not math.isclose(sum(weights), 1, abs_tol=1e-8):
        return {"success": False, "error": "权重必须非负且加总为1"}
    return {"success": True,
            "portfolio_return": sum(w*r for w, r in zip(weights, returns))}


import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pathlib import Path
import json
import baostock as bs


def result_frame(result):
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError("BaoStock查询失败：" + result.error_msg)
    return pd.DataFrame(rows, columns=result.fields)


@tool
def fetch_daily_data(stocks: list[str], start_date: str, end_date: str,
                     output_csv: str = "data/ashare_daily.csv") -> dict:
    """获取沪深A股前复权日线。代码如sh.600519，日期含两端。
    结束日期须早于今天；返回CSV路径供组合优化工具使用。
    """
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if not stocks or len(set(stocks)) != len(stocks):
        raise ValueError("股票列表不能为空或重复")
    if start > end or end.date() >= pd.Timestamp.now(tz="Asia/Shanghai").date():
        raise ValueError("请使用有序日期，结束日须早于今天")
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    try:
        calendar = result_frame(bs.query_trade_dates(
            start_date=start_date, end_date=end_date))
        expected = calendar.loc[calendar.is_trading_day == "1", "calendar_date"].tolist()
        frames = [result_frame(bs.query_history_k_data_plus(
            stock, "date,code,close,tradestatus", start_date=start_date,
            end_date=end_date, frequency="d", adjustflag="2")) for stock in stocks]
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_csv(path, index=False, encoding="utf-8-sig")
        meta = {"source": "BaoStock", "frequency": "d", "adjustment": "qfq",
                "stocks": stocks, "start_date": start_date, "end_date": end_date,
                "expected_trading_dates": expected,
                "retrieved_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat()}
        path.with_suffix(".metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"csv_path": str(path), "source": "BaoStock"}
    finally:
        bs.logout()


def load_daily_returns(csv_path):
    path = Path(csv_path)
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if meta.get("source") != "BaoStock" or meta.get("adjustment") != "qfq":
        raise ValueError("需要BaoStock前复权日线及其数据说明")
    if meta.get("frequency") != "d":
        raise ValueError("本章只接受日频数据")
    data = pd.read_csv(path, dtype={"code": str, "tradestatus": str})
    if data.duplicated(["date", "code"]).any() or (data.tradestatus != "1").any():
        raise ValueError("存在重复记录或停牌，请调整区间或资产池")
    prices = data.pivot(index="date", columns="code", values="close").sort_index()
    expected = meta["expected_trading_dates"]
    stocks = meta.get("stocks") or [x["code"] for x in meta["coverage"]]
    if set(prices.columns) != set(stocks) or set(prices.index) != set(expected):
        raise ValueError("行情覆盖与数据说明不一致，不能跨缺失日计算日收益")
    values = prices.to_numpy(dtype=float)
    if len(prices) < 61 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("需要至少61个共同交易日的完整正价格")
    returns = prices.pct_change(fill_method=None).iloc[1:]
    return returns, meta


def minimum_variance(covariance, max_weight=0.6):
    cov = np.asarray(covariance, dtype=float)
    n = len(cov)
    if n < 2 or not 1/n <= max_weight <= 1:
        raise ValueError("至少需要2个资产，且1/n <= 权重上限 <= 1")
    result = minimize(
        lambda w: 1e4 * (w @ cov @ w), np.full(n, 1/n),
        method="SLSQP", bounds=[(0, max_weight)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum()-1},
        options={"ftol": 1e-12, "maxiter": 300}
    )
    if not result.success:
        raise RuntimeError("优化未收敛：" + result.message)
    return result.x, str(result.message)


@tool
def classic_markowitz(csv_path: str = "data/ashare_daily.csv",
                      max_weight: float = 0.6) -> dict:
    """用真实前复权日收益的样本协方差计算最小方差组合。
    max_weight为单股票权重上限；输出年化样本波动率，不下单。
    """
    data, _ = load_daily_returns(csv_path)
    cov = data.cov().to_numpy()
    w, status = minimum_variance(cov, max_weight)
    return {"method": "经典最小方差", "assets": data.columns.tolist(),
            "weights": w.tolist(), "as_of": str(data.index[-1]),
            "annualized_sample_volatility": float(np.sqrt(252*(w @ cov @ w))),
            "solver_status": status}


from arch import arch_model

def fit_marginal_garch(data):
    residuals, variances = [], []
    for stock in data.columns:
        fit = arch_model(100*data[stock], mean="Constant",
                         vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
        if fit.convergence_flag != 0:
            raise RuntimeError("GARCH未收敛：" + stock)
        residuals.append(np.asarray(fit.std_resid))
        variances.append(fit.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    return np.column_stack(residuals), np.array(variances)/10000


def dcc_filter(z, a, b):
    qbar = z.T @ z / len(z)
    q = qbar.copy()
    loss = 0.0
    for shock in z:
        scale = np.sqrt(np.diag(q))
        correlation = q / np.outer(scale, scale)
        loss += (np.linalg.slogdet(correlation)[1]
                 + shock @ np.linalg.solve(correlation, shock)) / 2
        q = (1-a-b)*qbar + a*np.outer(shock, shock) + b*q
    return loss, q


def forecast_dcc_garch(data):
    z, variance = fit_marginal_garch(data)
    np.linalg.cholesky(z.T @ z / len(z))
    fit = minimize(
        lambda x: dcc_filter(z, x[0], x[1])[0], [0.03, 0.95],
        method="SLSQP", bounds=[(0, 0.999), (0, 0.999)],
        constraints={"type": "ineq", "fun": lambda x: 0.999-x.sum()},
        options={"ftol": 1e-8, "maxiter": 200}
    )
    if not fit.success:
        raise RuntimeError("DCC未收敛：" + fit.message)
    a, b = fit.x
    _, q_next = dcc_filter(z, a, b)
    scale = np.sqrt(np.diag(q_next))
    r_next = q_next / np.outer(scale, scale)
    h_next = r_next * np.sqrt(np.outer(variance, variance))
    return h_next, {"a": float(a), "b": float(b)}


@tool
def dcc_garch_markowitz(csv_path: str = "data/ashare_daily.csv",
                        max_weight: float = 0.6) -> dict:
    """拟合GARCH(1,1)和DCC(1,1)，预测下一交易日协方差并优化权重。
    使用真实前复权日收益；仅在明确要求动态风险分析时使用，不下单。
    """
    data, _ = load_daily_returns(csv_path)
    covariance, parameters = forecast_dcc_garch(data)
    w, status = minimum_variance(covariance, max_weight)
    return {"method": "DCC-GARCH最小方差", "assets": data.columns.tolist(),
            "weights": w.tolist(), "as_of": str(data.index[-1]),
            "horizon": "下一交易日", "dcc_parameters": parameters,
            "forecast_covariance": covariance.tolist(),
            "forecast_daily_volatility": float(np.sqrt(w @ covariance @ w)),
            "solver_status": status}


TOOL_INSTRUCTIONS = CHAT_INSTRUCTIONS + """
计算给定组合收益时使用portfolio_return。
获取沪深A股真实日线时使用fetch_daily_data，先明确股票代码与日期。
对已获取的日线做最小方差优化时使用classic_markowitz，传入CSV路径。
若本次请求已指定下载后的文件，直接使用该文件计算。
资产、日期或约束不清楚时先追问，不编造输入。
明确要求动态条件风险时使用dcc_garch_markowitz；概念解释无需调用工具。
只能依据工具成功返回的数值解释结果；失败时说明原因。
区分历史样本风险和未来风险，不声称已经执行交易。
本章工具不收费、不下单；获取行情需要联网，模型API另计费用。
"""


def create_tool_agent(model):
    return create_agent(
        model=model, tools=[portfolio_return, fetch_daily_data,
                     classic_markowitz, dcc_garch_markowitz],
        system_prompt=TOOL_INSTRUCTIONS, checkpointer=InMemorySaver()
    )
