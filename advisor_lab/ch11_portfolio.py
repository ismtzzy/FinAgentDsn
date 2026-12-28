"""Week 11：五分钟行情 → 日度 RC → HAR-Cholesky → gross 约束最小方差。

四个 LangChain @tool；行情和 RC 序列以文件传递，避免塞进模型上下文。
仅支持沪深 A 股，日期为北京时间，收益使用小数而不是百分数。
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from langchain_core.tools import tool


def _save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return str(path.resolve())


def _result_frame(result):
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(result.error_msg)
    return pd.DataFrame(rows, columns=result.fields)


def _resolve_stock(bs, stock):
    value = stock.strip().lower()
    if re.fullmatch(r"\d{6}", value):
        value = ("sh." if value.startswith("6") else "sz.") + value
    if re.fullmatch(r"(?:sh|sz)\.\d{6}", value):
        info = _result_frame(bs.query_stock_basic(code=value))
    else:
        info = _result_frame(bs.query_stock_basic(code_name=stock.strip()))
    info = info[(info["type"] == "1") & info["code"].str.startswith(("sh.", "sz."))]
    exact = info[info["code_name"] == stock.strip()]
    if len(exact) == 1:
        info = exact
    if len(info) != 1:
        raise ValueError(f"股票 {stock!r} 无法唯一识别，请用代码；候选："
                         f"{info[['code', 'code_name']].to_dict('records')}")
    return info.iloc[0]["code"], info.iloc[0]["code_name"]


@tool
def fetch_five_minute_data(assets: list[str], start_date: str, end_date: str,
                           output_csv: str = "data/five_minute.csv") -> dict:
    """按名称或代码获取沪深 A 股指定起止日期（含两端）的五分钟 OHLCV。

    assets 如 ['贵州茅台', '000001', 'sh.600036']。使用 BaoStock 不复权行情；
    输出 CSV 供 estimate_realized_covariance 使用。返回实际覆盖及缺失交易日。
    不支持分钟级起止边界。请请求已经结束的交易日。
    """
    import baostock as bs

    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if not assets or start > end or start != start.normalize() or end != end.normalize():
        raise ValueError("请提供非空股票列表和有序的完整日期 YYYY-MM-DD")
    if end.date() >= pd.Timestamp.now(tz="Asia/Shanghai").date():
        raise ValueError("为避免未完成交易日，请将 end_date 设为今天之前")
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    try:
        calendar = _result_frame(bs.query_trade_dates(start_date=start.strftime("%Y-%m-%d"),
                                                     end_date=end.strftime("%Y-%m-%d")))
        expected = set(calendar.loc[calendar["is_trading_day"] == "1", "calendar_date"])
        frames, coverage, seen = [], [], set()
        for stock in assets:
            code, name = _resolve_stock(bs, stock)
            if code in seen:
                raise ValueError(f"股票重复：{code}")
            seen.add(code)
            df = _result_frame(bs.query_history_k_data_plus(
                code, "date,time,code,open,high,low,close,volume,amount",
                start_date=start.strftime("%Y-%m-%d"), end_date=end.strftime("%Y-%m-%d"),
                frequency="5", adjustflag="3"))
            if df.empty:
                raise ValueError(f"{code} 在指定区间没有五分钟数据")
            df["timestamp"] = pd.to_datetime(df["time"], format="%Y%m%d%H%M%S%f")
            df["name"] = name
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                df[col] = pd.to_numeric(df[col], errors="raise")
            frames.append(df[["timestamp", "code", "name", "open", "high", "low", "close", "volume", "amount"]])
            coverage.append({"code": code, "name": name, "bars": len(df),
                             "first": str(df.timestamp.min()), "last": str(df.timestamp.max()),
                             "missing_trading_dates": sorted(expected - set(df["date"]))})
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_csv(path, index=False, encoding="utf-8-sig")
        report = {"csv_path": str(path.resolve()), "source": "BaoStock", "adjustment": "none",
                  "start_date": start_date, "end_date": end_date, "coverage": coverage,
                  "expected_trading_dates": sorted(expected)}
        _save_json(path.with_suffix(".metadata.json"), report)
        return report
    finally:
        bs.logout()


def _grid():
    return [f"{m // 60:02d}:{m % 60:02d}:00" for m in
            list(range(575, 691, 5)) + list(range(785, 901, 5))]


@tool
def estimate_realized_covariance(csv_path: str, start_date: str, end_date: str,
                                 output_json: str = "data/realized_covariance.json") -> dict:
    """从多股票五分钟 CSV 估计日度 RC 序列和区间累计 RC（起止日期含两端）。

    CSV 至少包含 timestamp, code, open, close。固定股票顺序；每只股票每天须有
    48 根完整 bar，缺失则报错，不填充、不成对删行。每个半日首根使用 open→close，
    其余使用相邻 close 的对数差，因此排除隔夜和午休跳跃。不除以 bar 数、不去均值。
    """
    df = pd.read_csv(csv_path, dtype={"code": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start > end:
        raise ValueError("起始日期不能晚于结束日期")
    # 股票全集取自原文件，避免某只股票在指定区间完全缺失时被静默删除。
    assets = sorted(df.code.unique().tolist())
    dates = df.timestamp.dt.normalize()
    df = df[(dates >= start) & (dates <= end)].copy()
    if df.empty or not assets:
        raise ValueError("指定区间没有数据")
    if df.duplicated(["timestamp", "code"]).any():
        raise ValueError("存在重复股票时间戳")
    prices = df[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("价格必须为有限正数")
    df["date"] = df.timestamp.dt.strftime("%Y-%m-%d")
    metadata_path = Path(csv_path).with_suffix(".metadata.json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        missing = [d for d in metadata.get("expected_trading_dates", [])
                   if start <= pd.Timestamp(d) <= end and d not in set(df["date"])]
        if missing:
            raise ValueError(f"行情缺少完整交易日：{missing}")
    daily = []
    for date, day in df.groupby("date", sort=True):
        returns = []
        for stock in assets:
            bars = day[day.code == stock].sort_values("timestamp")
            if bars.timestamp.dt.strftime("%H:%M:%S").tolist() != _grid():
                raise ValueError(f"{date} {stock} 不是完整的 48 根五分钟行情；请补齐数据或调整区间/股票池")
            close = bars.close.to_numpy(float)
            previous = np.roll(close, 1)
            previous[[0, 24]] = bars.open.to_numpy(float)[[0, 24]]
            returns.append(np.log(close / previous))
        r = np.array(returns).T
        daily.append({"date": date, "n_returns": len(r), "matrix": (r.T @ r).tolist()})
    total = np.sum([x["matrix"] for x in daily], axis=0)
    obj = {"assets": assets, "daily": daily, "period_sum": total.tolist(),
           "period_daily_average": (total / len(daily)).tolist(), "unit": "decimal_return_squared",
           "session_convention": "half-day open-to-close; excludes overnight and lunch jumps"}
    return {"rc_path": _save_json(output_json, obj), "assets": assets, "n_days": len(daily),
            "first_date": daily[0]["date"], "last_date": daily[-1]["date"],
            "note": "区间累计值不是下一日预测；预测工具使用 daily 序列"}


def _positive_definite(matrix, *, strict=True):
    """内部数值处理；strict=False 时仅消除浮点误差导致的微小负特征值。"""
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("协方差矩阵必须为有限数值方阵")
    if not np.allclose(a, a.T, rtol=1e-8, atol=1e-12):
        raise ValueError("协方差矩阵不对称")
    a = (a + a.T) / 2
    scale = float(np.trace(a) / len(a))
    eigenvalues = np.linalg.eigvalsh(a)
    smallest = float(eigenvalues[0])
    if scale <= 0 or smallest < -1e-8 * scale:
        raise ValueError("矩阵非半正定或无有效波动")
    # 阈值由浮点精度与矩阵尺度自动确定，不是 HAR 回归的惩罚参数。
    # 正定时限制谱条件数约为 1/sqrt(eps)；优化器只要求半正定。
    floor = np.sqrt(np.finfo(float).eps) * eigenvalues[-1] if strict else 0.0
    shift = float(max(0.0, floor - smallest))
    return a + shift * np.eye(len(a)), shift


@tool
def forecast_realized_covariance(rc_path: str, as_of: str = "") -> dict:
    """按 Chiriac–Voev (2011) 式(5)预测下一个交易日的日内 RC。

    HAR-Cholesky 使用 1/5/10/20 日均值、元素特定截距和四个共享 OLS 斜率。
    as_of 为信息截止日期，空字符串表示全部历史；至少 40 日，建议 120 日以上。
    正定性不足时自动添加数值对角修正并返回修正量，无需客户提供阈值；不作非线性偏差校正。
    """
    obj = json.loads(Path(rc_path).read_text(encoding="utf-8"))
    days = sorted([d for d in obj["daily"] if not as_of or d["date"] <= as_of], key=lambda d: d["date"])
    if len(days) < 40:
        raise ValueError("至少需要 40 个完整交易日；建议 120 日以上")
    if len({d['date'] for d in days}) != len(days):
        raise ValueError("RC 日期重复")
    n = len(obj["assets"])
    indices = np.tril_indices(n)
    factors, shifts = [], []
    for d in days:
        a, shift = _positive_definite(d["matrix"])
        if a.shape != (n, n):
            raise ValueError("矩阵维度与股票顺序不符")
        factors.append(np.linalg.cholesky(a)[indices])
        shifts.append(shift)
    x = np.asarray(factors)
    windows = [1, 5, 10, 20]
    # z: 样本日 × Cholesky 元素 × 4；y: 样本日 × 元素。
    z = np.array([[x[t-h+1:t+1].mean(axis=0) for h in windows]
                  for t in range(19, len(x)-1)]).transpose(0, 2, 1)
    y = x[20:]
    z_mean, y_mean = z.mean(axis=0), y.mean(axis=0)
    # 对每个元素在时间维度去均值，等价于带元素固定截距的 pooled OLS。
    design = (z-z_mean).reshape(-1, 4)
    beta, _, rank, _ = np.linalg.lstsq(design, (y-y_mean).ravel(), rcond=None)
    intercept = y_mean - z_mean @ beta
    latest = np.stack([x[-h:].mean(axis=0) for h in windows], axis=1)
    predicted_factor = np.zeros((n, n))
    predicted_factor[indices] = intercept + latest @ beta
    forecast, forecast_shift = _positive_definite(predicted_factor @ predicted_factor.T)
    return {"assets": obj["assets"], "covariance": forecast.tolist(),
            "as_of": days[-1]["date"], "horizon": "next_trading_day_intraday",
            "method": "HAR-Cholesky (1,5,10,20), shared slopes, plug-in",
            "n_days": len(days), "n_training_days": len(y), "slopes": beta.tolist(),
            "design_rank": int(rank), "regularized_days": int(np.count_nonzero(shifts)),
            "max_training_diagonal_shift": float(max(shifts)),
            "forecast_diagonal_shift": forecast_shift,
            "numerical_policy": "自动对角修正：特征值下限=sqrt(float64机器精度)×最大特征值；不是岭回归",
            "warning": "OLS 设计矩阵秩不足，系数不唯一" if rank < 4 else ""}


@tool
def optimize_portfolio(assets: list[str], covariance: list[list[float]],
                       gross_constraint: float = 1.0, budget: float = 1.0) -> dict:
    """按给定股票顺序和预测协方差求最小方差配置：sum(w)=1, sum(abs(w))<=c。

    c>=1；c=1 禁止做空，c>1 允许有限空头。budget 是投资本金，金额可为负（空头）。
    不估计收益，不生成订单。返回权重、金额、日内预测风险与等权比较。
    """
    c = gross_constraint
    if not np.isfinite(c) or c < 1 or not np.isfinite(budget) or budget <= 0:
        raise ValueError("gross_constraint 必须 >=1，budget 必须为有限正数")
    n = len(assets)
    if n == 0 or len(set(assets)) != n:
        raise ValueError("股票列表不能为空或重复")
    a, shift = _positive_definite(covariance, strict=False)
    if a.shape != (n, n):
        raise ValueError("股票列表长度与矩阵维度不一致")
    scaled = a / np.mean(np.diag(a))  # 防止小数收益的微小方差让求解器过早停止。
    # w = u-v，u,v>=0；sum(u+v)<=c 将绝对值约束变为线性约束。
    def objective(z):
        w = z[:n]-z[n:]
        return float(w @ scaled @ w)

    def gradient(z):
        g = 2 * scaled @ (z[:n]-z[n:])
        return np.r_[g, -g]

    signs = np.r_[np.ones(n), -np.ones(n)]
    result = minimize(objective, np.r_[np.ones(n)/n, np.zeros(n)], jac=gradient,
                      method="SLSQP", bounds=[(0, None)]*(2*n),
                      constraints=[{"type": "eq", "fun": lambda z: signs @ z-1,
                                    "jac": lambda z: signs},
                                   {"type": "ineq", "fun": lambda z: c-z.sum(),
                                    "jac": lambda z: -np.ones(2*n)}],
                      options={"ftol": 1e-11, "maxiter": 1000})
    w = result.x[:n]-result.x[n:]
    if not result.success or abs(w.sum()-1) > 1e-7 or np.abs(w).sum() > c+1e-7:
        raise RuntimeError(f"组合求解失败：{result.message}")
    equal = np.ones(n)/n
    return {"weights": dict(zip(assets, w.tolist())),
            "amounts": dict(zip(assets, (budget*w).tolist())),
            "gross_constraint": c, "gross_exposure": float(np.abs(w).sum()),
            "net_exposure": float(w.sum()), "short_exposure": float(-w[w < 0].sum()),
            "predicted_intraday_volatility": float(np.sqrt(w @ a @ w)),
            "equal_weight_intraday_volatility": float(np.sqrt(equal @ a @ equal)),
            "diagonal_shift": shift, "solver_status": str(result.message)}


WEEK11_TOOLS = [fetch_five_minute_data, estimate_realized_covariance,
                forecast_realized_covariance, optimize_portfolio]





def _market_data(assets, start_date, end_date, data_dir):
    """仅重用股票及请求日期完全匹配的五分钟行情缓存；新请求在线下载。"""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(json.dumps([sorted(assets),start_date,end_date,'5min']).encode()).hexdigest()[:12]
    path = root/f'5min_{signature}.csv'
    bundled = root/'ashare_5min.csv'
    for candidate in [path, bundled]:
        sidecar = candidate.with_suffix('.metadata.json')
        if not candidate.exists() or not sidecar.exists():
            continue
        meta = json.loads(sidecar.read_text(encoding='utf-8'))
        aliases = {}
        for item in meta['coverage']:
            for alias in [item['code'],item['code'].split('.')[-1],item['name']]:
                aliases[alias] = item['code']
        resolved = [aliases.get(s.strip()) for s in assets]
        if (None not in resolved and len(resolved)==len(set(resolved))
                and set(resolved)=={c['code'] for c in meta['coverage']}
                and meta['start_date']==start_date and meta['end_date']==end_date):
            return str(candidate), True
    report = fetch_five_minute_data.invoke({'assets':assets,'start_date':start_date,'end_date':end_date,'output_csv':str(path)})
    return report['csv_path'], False


@tool
def high_frequency_portfolio(assets: list[str], start_date: str, end_date: str,
                              covariance_source: str = 'har', gross_constraint: float = 1.0,
                              budget: float = 100000.0,
                              data_dir: str = 'data') -> dict:
    """短期股票配置：真实五分钟取数→逐日 RC→HAR 或最近日 RC→gross 最小方差。

    covariance_source 为 har/latest。仅预测下一交易日日内风险，适用于滚动配置教学。
    若请求较长短期持有，结果仍只是首个再平衡日建议，不能充当整个持有期预测。
    """
    if covariance_source not in ['har','latest']:
        raise ValueError('covariance_source 必须为 har/latest')
    csv, cached = _market_data(assets,start_date,end_date,data_dir)
    rc_report = estimate_realized_covariance.invoke({'csv_path':csv,'start_date':start_date,
        'end_date':end_date,'output_json':str(Path(csv).with_suffix('.rc.json'))})
    rc = json.loads(Path(rc_report['rc_path']).read_text(encoding='utf-8'))
    if covariance_source == 'har':
        forecast = forecast_realized_covariance.invoke({'rc_path':rc_report['rc_path']})
        matrix = forecast['covariance']
    else:
        matrix = rc['daily'][-1]['matrix']
    result = optimize_portfolio.invoke({'assets':rc['assets'],'covariance':matrix,
        'gross_constraint':gross_constraint,'budget':budget})
    return {**result, 'method':f'hf_{covariance_source}', 'as_of':rc['daily'][-1]['date'],
            'first_date':rc['daily'][0]['date'], 'n_days':len(rc['daily']), 'data_path':csv,
            'cache_used':cached, 'source':'BaoStock', 'risk_scope':'next_trading_day_intraday',
            'tool_chain':['fetch_five_minute_data (cache)' if cached else 'fetch_five_minute_data',
                          'estimate_realized_covariance'] +
                         (['forecast_realized_covariance'] if covariance_source=='har' else []) + ['optimize_portfolio'],
            'limitations':'首个再平衡日的日内风险；不含隔夜/午休跳跃、交易成本。未预测收益。'}

PORTFOLIO_TOOLS = [high_frequency_portfolio]

def prepare_analysis(*, extra_tools, extra_instructions):
    from functools import partial
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver
    from . import ch04_tools
    from .ch03_memory import chat
    from .notebook_setup import prepare_analysis as prepare_base

    model, _, _, fundamental_chain = prepare_base()
    tool_agent = create_agent(
        model=model,
        tools=[ch04_tools.portfolio_return, ch04_tools.fetch_daily_data,
               ch04_tools.classic_markowitz, ch04_tools.dcc_garch_markowitz, *extra_tools],
        system_prompt=ch04_tools.TOOL_INSTRUCTIONS + "\n" + extra_instructions,
        checkpointer=InMemorySaver(),
    )
    chat_v3 = partial(chat, agent=tool_agent)
    return model, tool_agent, chat_v3, fundamental_chain
