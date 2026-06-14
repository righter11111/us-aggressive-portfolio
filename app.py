import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
import yfinance as yf

st.set_page_config(page_title="US Aggressive Portfolio", layout="wide")

st.title("🇺🇸 US Aggressive Portfolio")
st.markdown(
    "Агрессивная стратегия: YINN, TMF, VT, UPRO. "
    "Покупки только на просадках. Годовая ребалансировка. "
    "Автоматическое пополнение при покупке. Стоимость в USD и RUB."
)

# === 1. ЗАГРУЗКА ДАННЫХ ===
def get_stock_data(ticker, from_date, till_date):
    try:
        df = yf.download(ticker, start=from_date, end=till_date, progress=False)
        if df.empty:
            return pd.DataFrame()
        
        if isinstance(df.columns, pd.MultiIndex):
            close_col = df.columns.get_level_values(0) == 'Close'
            if close_col.any():
                df = df.loc[:, close_col]
                if isinstance(df, pd.DataFrame) and len(df.columns) == 1:
                    df = df.iloc[:, 0].to_frame(name='close')
                else:
                    df.columns = ['close']
            else:
                return pd.DataFrame()
        else:
            if 'Close' in df.columns:
                df = df[['Close']].copy()
                df.columns = ['close']
            else:
                return pd.DataFrame()
        return df
    except Exception as e:
        st.error(f"Ошибка загрузки {ticker}: {e}")
        return pd.DataFrame()

def get_usd_rub_rate(from_date, till_date):
    try:
        df = yf.download('USDRUB=X', start=from_date, end=till_date, progress=False)
        if df.empty:
            dates = pd.date_range(start=from_date, end=till_date, freq='B')
            return pd.DataFrame({'usd_rub': 90.0}, index=dates)
        
        if isinstance(df.columns, pd.MultiIndex):
            close_col = df.columns.get_level_values(0) == 'Close'
            if close_col.any():
                df = df.loc[:, close_col]
                if isinstance(df, pd.DataFrame) and len(df.columns) == 1:
                    df = df.iloc[:, 0].to_frame(name='usd_rub')
                else:
                    df.columns = ['usd_rub']
            else:
                raise ValueError("Нет колонки Close")
        else:
            if 'Close' in df.columns:
                df = df[['Close']].copy()
                df.columns = ['usd_rub']
            else:
                raise ValueError("Нет колонки Close")
        
        df = df.ffill().bfill()
        return df
    except Exception as e:
        st.warning(f"Не удалось загрузить курс USD/RUB: {e}")
        dates = pd.date_range(start=from_date, end=till_date, freq='B')
        return pd.DataFrame({'usd_rub': 90.0}, index=dates)

# === 2. МЕТРИКИ ===
def calculate_metrics(equity_df, total_invested):
    if equity_df.empty or total_invested == 0:
        return 0, 0, 0
    
    equity_df = equity_df.copy()
    equity_df['Peak'] = equity_df['Портфель_USD'].cummax()
    equity_df['Drawdown'] = (equity_df['Peak'] - equity_df['Портфель_USD']) / equity_df['Peak'] * 100
    max_drawdown = equity_df['Drawdown'].max()
    
    equity_df['Daily_Return'] = equity_df['Портфель_USD'].pct_change()
    volatility = equity_df['Daily_Return'].std() * np.sqrt(252) * 100
    
    final_value = equity_df['Портфель_USD'].iloc[-1]
    total_return_pct = ((final_value - total_invested) / total_invested) * 100
    
    days = (equity_df['Дата'].iloc[-1] - equity_df['Дата'].iloc[0]).days
    annual_return = (total_return_pct / days) * 365 if days > 0 else 0
    
    sharpe_ratio = (annual_return - 4.5) / volatility if volatility > 0 else 0
    
    return max_drawdown, sharpe_ratio, volatility

# === 3. ДВИЖОК СТРАТЕГИИ ===
def run_portfolio_strategy(df_data, initial_capital, purchase_amount, 
                          targets, drop_threshold, rebalance_threshold, 
                          commission_pct, df_usd_rub, df_spy):
    if df_data.empty:
        return 0, 0, 0, {}, 0, 0, pd.DataFrame(), pd.DataFrame()

    df = df_data.dropna()
    if df.empty:
        return 0, 0, 0, {}, 0, 0, pd.DataFrame(), pd.DataFrame()
    
    df = df.join(df_usd_rub, how='left').ffill()
    
    spy_available = False
    if not df_spy.empty:
        df_spy = df_spy.rename(columns={'close': 'spy_close'})
        df = df.join(df_spy, how='left').ffill()
        if 'spy_close' in df.columns:
            spy_available = True
    
    df['month'] = df.index.month
    df['day'] = df.index.day
    
    cash = 0.0
    shares = {t: 0.0 for t in targets.keys()}
    total_invested = initial_capital
    
    # S&P 500 для сравнения (DCA - такие же пополнения)
    spy_shares = 0.0
    spy_total_invested = initial_capital
    if spy_available and initial_capital > 0:
        initial_price_spy = df.iloc[0]['spy_close']
        if initial_price_spy > 0:
            spy_shares = initial_capital / initial_price_spy
    
    prev_month_prices = {t: None for t in targets.keys()}
    
    trades_log = []
    equity_curve = []
    is_first_day = True
    
    last_rebalance_year = None

    for date, row in df.iterrows():
        prices = {t: row[f'close_{t}'] for t in targets.keys()}
        usd_rub = row['usd_rub'] if 'usd_rub' in row else 90.0
        
        if any(pd.isna(p) or p <= 0 for p in prices.values()):
            continue

        # 1. Стартовая покупка
        if is_first_day:
            is_first_day = False
            for ticker, pct in targets.items():
                amount = initial_capital * (pct / 100.0)
                comm = amount * (commission_pct / 100.0)
                net_amount = amount - comm
                to_buy = int(net_amount / prices[ticker])
                if to_buy > 0:
                    cost = to_buy * prices[ticker]
                    shares[ticker] += to_buy
                    prev_month_prices[ticker] = prices[ticker]
                    trades_log.append({
                        'Дата': date.strftime('%Y-%m-%d'), 'Тип': 'Стартовая покупка', 'Фонд': ticker,
                        'Цена': round(prices[ticker], 2), 'Паи': to_buy, 
                        'Сумма_USD': round(cost, 2), 'Сумма_RUB': round(cost * usd_rub, 2)
                    })

        # 2. Ежемесячная проверка просадок
        if 1 <= row['day'] <= 3:
            current_month = date.month
            current_year = date.year
            
            # Проверяем просадки
            tickers_with_drop = []
            for ticker in targets.keys():
                if prev_month_prices[ticker] is not None:
                    prev_price = prev_month_prices[ticker]
                    current_price = prices[ticker]
                    drop = (prev_price - current_price) / prev_price
                    
                    if drop >= (drop_threshold / 100.0):
                        tickers_with_drop.append((ticker, drop))
            
            # Автопополнение ОДИН РАЗ, если есть хотя бы одна просадка
            if tickers_with_drop and purchase_amount > 0:
                cash += purchase_amount
                total_invested += purchase_amount
                
                # S&P 500 DCA - такие же пополнения
                if spy_available and 'spy_close' in row and not pd.isna(row['spy_close']):
                    spy_shares += purchase_amount / row['spy_close']
                    spy_total_invested += purchase_amount
                
                first_ticker, first_drop = tickers_with_drop[0]
                trades_log.append({
                    'Дата': date.strftime('%Y-%m-%d'), 'Тип': 'Автопополнение', 'Фонд': '-',
                    'Цена': 0, 'Паи': 0,
                    'Просадка': f"{first_drop*100:.1f}% ({len(tickers_with_drop)} фондов)",
                    'Сумма_USD': round(purchase_amount, 2), 'Сумма_RUB': round(purchase_amount * usd_rub, 2)
                })
            
            # Покупаем фонды с просадкой
            for ticker, drop in tickers_with_drop:
                current_price = prices[ticker]
                
                if cash > prices[ticker]:
                    target_pct = targets[ticker] / 100.0
                    amount_to_invest = cash * target_pct
                    comm = amount_to_invest * (commission_pct / 100.0)
                    to_buy = int((amount_to_invest - comm) / current_price)
                    
                    if to_buy > 0:
                        cost = to_buy * current_price
                        cash -= cost
                        shares[ticker] += to_buy
                        trades_log.append({
                            'Дата': date.strftime('%Y-%m-%d'), 'Тип': 'Покупка на просадке', 'Фонд': ticker,
                            'Цена': round(current_price, 2), 'Паи': to_buy,
                            'Просадка': f"{drop*100:.1f}%",
                            'Сумма_USD': round(cost, 2), 'Сумма_RUB': round(cost * usd_rub, 2)
                        })
            
            for ticker in targets.keys():
                prev_month_prices[ticker] = prices[ticker]
            
            # 3. Годовая ребалансировка
            if current_month == 1 and current_year != last_rebalance_year:
                last_rebalance_year = current_year
                
                portfolio_value = sum(shares[t] * prices[t] for t in targets.keys())
                if portfolio_value > 0:
                    needs_rebalance = False
                    for ticker, pct in targets.items():
                        current_pct = (shares[ticker] * prices[ticker] / portfolio_value) * 100
                        if abs(current_pct - pct) > rebalance_threshold:
                            needs_rebalance = True
                            break
                    
                    if needs_rebalance:
                        for ticker, pct in targets.items():
                            current_val = shares[ticker] * prices[ticker]
                            target_val = portfolio_value * (pct / 100.0)
                            diff = current_val - target_val
                            if diff > prices[ticker]:
                                to_sell = int(diff / prices[ticker])
                                revenue = to_sell * prices[ticker]
                                comm = revenue * (commission_pct / 100.0)
                                cash += (revenue - comm)
                                shares[ticker] -= to_sell
                                trades_log.append({
                                    'Дата': date.strftime('%Y-%m-%d'), 'Тип': 'Ребалансировка (продажа)', 'Фонд': ticker,
                                    'Цена': round(prices[ticker], 2), 'Паи': -to_sell,
                                    'Сумма_USD': round(revenue, 2), 'Сумма_RUB': round(revenue * usd_rub, 2)
                                })
                        
                        portfolio_value = sum(shares[t] * prices[t] for t in targets.keys())
                        
                        for ticker, pct in targets.items():
                            current_val = shares[ticker] * prices[ticker]
                            target_val = portfolio_value * (pct / 100.0)
                            diff = target_val - current_val
                            if diff > prices[ticker] and cash > prices[ticker]:
                                comm = cash * (commission_pct / 100.0)
                                to_buy = int((cash - comm) / prices[ticker])
                                if to_buy > 0:
                                    cost = to_buy * prices[ticker]
                                    cash -= cost
                                    shares[ticker] += to_buy
                                    trades_log.append({
                                        'Дата': date.strftime('%Y-%m-%d'), 'Тип': 'Ребалансировка (покупка)', 'Фонд': ticker,
                                        'Цена': round(prices[ticker], 2), 'Паи': to_buy,
                                        'Сумма_USD': round(cost, 2), 'Сумма_RUB': round(cost * usd_rub, 2)
                                    })

        # 4. Оценка портфеля
        portfolio_value = sum(shares[t] * prices[t] for t in targets.keys())
        total_value_usd = portfolio_value + cash
        total_value_rub = total_value_usd * usd_rub
        
        # S&P 500 стоимость
        spy_value = 0.0
        if spy_available and 'spy_close' in row and not pd.isna(row['spy_close']):
            spy_value = spy_shares * row['spy_close']
        
        equity_curve.append({
            'Дата': date,
            'Портфель_USD': total_value_usd,
            'Портфель_RUB': total_value_rub,
            'Только акции/облигации_USD': portfolio_value,
            'Кэш_USD': cash,
            'Курс USD/RUB': usd_rub,
            'S&P 500 DCA': spy_value,
            'S&P 500 (начальный капитал)': (initial_capital / df.iloc[0]['spy_close'] * row['spy_close']) if spy_available and 'spy_close' in row else 0
        })

    final_value_usd = sum(shares[t] * df.iloc[-1][f'close_{t}'] for t in targets.keys()) + cash
    final_value_rub = final_value_usd * df.iloc[-1]['usd_rub'] if 'usd_rub' in df.iloc[-1] else final_value_usd * 90
    total_return = ((final_value_usd - total_invested) / total_invested * 100) if total_invested > 0 else 0
    
    return total_invested, final_value_usd, final_value_rub, total_return, shares, cash, pd.DataFrame(trades_log), pd.DataFrame(equity_curve)

# === 4. ИНТЕРФЕЙС ===
st.sidebar.header("⚙️ Параметры портфеля")
initial_capital = st.sidebar.number_input("Начальный капитал (USD)", min_value=0, max_value=1000000, value=1000, step=100)

st.sidebar.markdown("---")
st.sidebar.subheader("Целевые доли портфеля (%)")
pct_yinn = st.sidebar.slider("YINN (Китай 3x)", 0, 100, 10)
pct_tmf = st.sidebar.slider("TMF (Облигации 3x)", 0, 100, 10)
pct_vt = st.sidebar.slider("VT (Весь мир)", 0, 100, 30)
pct_upro = st.sidebar.slider("UPRO (S&P 500 3x)", 0, 100, 50)

targets = {'YINN': pct_yinn, 'TMF': pct_tmf, 'VT': pct_vt, 'UPRO': pct_upro}
total_pct = sum(targets.values())
if total_pct != 100:
    st.sidebar.error(f"⚠️ Сумма долей должна быть 100%! Сейчас: {total_pct}%")

st.sidebar.markdown("---")
st.sidebar.subheader("Автоматическое пополнение")
purchase_amount = st.sidebar.number_input(
    "Сумма автопополнения при каждой покупке (USD)", 
    min_value=0, max_value=100000, value=100, step=100,
    help="Сколько денег автоматически добавлять при каждой покупке на просадке"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Настройки робота")
drop_threshold = st.sidebar.slider("Порог просадки для покупки (%)", 1.0, 30.0, 10.0, 1.0,
                                    help="Если фонд упал на X% от цены предыдущего месяца — покупаем")
rebalance_threshold = st.sidebar.slider("Порог ребалансировки (%)", 1.0, 30.0, 10.0, 1.0)
commission_pct = st.sidebar.slider("Комиссия брокера (%)", 0.0, 1.0, 0.0, 0.01)

st.sidebar.markdown("---")
from_date = st.sidebar.date_input("Начало", value=datetime.date(2012, 1, 1))
till_date = st.sidebar.date_input("Конец", value=datetime.date(2026, 6, 12))

if st.sidebar.button("🚀 Рассчитать портфель", type="primary"):
    if total_pct != 100:
        st.error("❌ Сумма целевых долей должна быть ровно 100%!")
    elif from_date > till_date:
        st.error("❌ Дата начала не может быть позже даты окончания!")
    else:
        with st.spinner("Загружаю данные..."):
            tickers = ['YINN', 'TMF', 'VT', 'UPRO']
            df_dict = {}
            missing = []
            for t in tickers:
                df = get_stock_data(t, from_date.strftime('%Y-%m-%d'), till_date.strftime('%Y-%m-%d'))
                if df.empty:
                    missing.append(t)
                else:
                    df = df.rename(columns={'close': f'close_{t}'})
                    df_dict[t] = df
            
            df_spy = get_stock_data('^GSPC', from_date.strftime('%Y-%m-%d'), till_date.strftime('%Y-%m-%d'))
            if not df_spy.empty:
                st.success(f"✅ S&P 500 загружен: {len(df_spy)} записей")
            
            df_usd_rub = get_usd_rub_rate(from_date.strftime('%Y-%m-%d'), till_date.strftime('%Y-%m-%d'))
            
            if missing:
                st.error(f"❌ Нет данных по ETF: {', '.join(missing)}")
            else:
                df_merged = df_dict['YINN']
                for t in tickers[1:]:
                    df_merged = pd.merge(df_merged, df_dict[t], left_index=True, right_index=True, how='inner')
                
                if df_merged.empty:
                    st.error("❌ Нет пересекающихся торговых дней")
                else:
                    invested, final_val_usd, final_val_rub, ret_pct, shares, cash, trades_df, equity_df = run_portfolio_strategy(
                        df_merged, initial_capital, purchase_amount,
                        targets, drop_threshold, rebalance_threshold, commission_pct, df_usd_rub, df_spy
                    )
                    
                    max_dd, sharpe, volatility = calculate_metrics(equity_df, invested)
                    
                    st.success("✅ Расчет завершен!")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Всего внесено (USD)", f"${invested:,.0f}")
                    col2.metric("Итоговая стоимость", f"${final_val_usd:,.0f} / ₽{final_val_rub:,.0f}", delta=f"{ret_pct:.2f}%")
                    col3.metric("Свободный кэш", f"${cash:,.0f}")
                    col4.metric("Количество автопополнений", f"{len(trades_df[trades_df['Тип'] == 'Автопополнение'])}")
                    
                    st.subheader("📊 Профессиональные метрики")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Максимальная просадка", f"-{max_dd:.2f}%")
                    col2.metric("Коэффициент Шарпа", f"{sharpe:.2f}")
                    col3.metric("Годовая волатильность", f"{volatility:.2f}%")
                    
                    st.subheader("📈 Текущее распределение")
                    portfolio_value = sum(shares[t] * df_merged.iloc[-1][f'close_{t}'] for t in targets.keys())
                    if portfolio_value > 0:
                        for t, pct in targets.items():
                            current_val = shares[t] * df_merged.iloc[-1][f'close_{t}']
                            current_pct = (current_val / portfolio_value) * 100
                            st.metric(f"{t} (Цель {pct}%)", f"${current_val:,.0f} ({current_pct:.1f}%)", delta=f"{shares[t]:,.0f} паев")

                    # График СРАВНЕНИЯ
                    st.subheader("📈 Сравнение стратегий")
                    fig, ax = plt.subplots(figsize=(14, 6))
                    ax.plot(equity_df['Дата'], equity_df['Портфель_USD'], label='Наш портфель (USD)', color='green', linewidth=2.5)
                    
                    # S&P 500 DCA (честное сравнение)
                    if 'S&P 500 DCA' in equity_df.columns:
                        spy_dca_data = equity_df['S&P 500 DCA']
                        if not spy_dca_data.isna().all() and spy_dca_data.max() > 0:
                            ax.plot(equity_df['Дата'], spy_dca_data, 
                                   label='S&P 500 DCA (такие же пополнения)', 
                                   color='purple', linestyle='--', linewidth=2, alpha=0.7)
                            
                            final_spy_dca = spy_dca_data.iloc[-1]
                            st.info(f"🔍 S&P 500 DCA: финальная стоимость=${final_spy_dca:,.0f}")
                    
                    # S&P 500 только начальный капитал (для справки)
                    if 'S&P 500 (начальный капитал)' in equity_df.columns:
                        spy_initial_data = equity_df['S&P 500 (начальный капитал)']
                        if not spy_initial_data.isna().all() and spy_initial_data.max() > 0:
                            ax.plot(equity_df['Дата'], spy_initial_data, 
                                   label='S&P 500 (только начальный капитал)', 
                                   color='red', linestyle=':', linewidth=1.5, alpha=0.5)
                    
                    ax.plot(equity_df['Дата'], equity_df['Только акции/облигации_USD'], 
                           label='Только YINN/TMF/VT/UPRO', color='blue', linestyle='--', alpha=0.6)
                    ax.plot(equity_df['Дата'], equity_df['Кэш_USD'], 
                           label='Кэш (ожидание просадки)', color='orange', linestyle='--', alpha=0.6)
                    ax.set_title("Сравнение стратегий", fontsize=14, fontweight='bold')
                    ax.set_ylabel("Стоимость (USD)")
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    st.pyplot(fig)
                    
                    # График курса
                    st.subheader("💱 Курс USD/RUB")
                    fig2, ax2 = plt.subplots(figsize=(14, 4))
                    try:
                        if not equity_df['Курс USD/RUB'].isna().all() and equity_df['Курс USD/RUB'].std() > 0:
                            ax2.plot(equity_df['Дата'], equity_df['Курс USD/RUB'], label='USD/RUB', color='red', linewidth=2)
                            ax2.set_title("Курс доллара к рублю", fontsize=14, fontweight='bold')
                            ax2.set_ylabel("RUB per USD")
                            ax2.grid(True, alpha=0.3)
                            ax2.legend()
                    except:
                        pass
                    st.pyplot(fig2)
                    
                    if not trades_df.empty:
                        st.subheader("📋 Журнал всех операций")
                        st.dataframe(trades_df.reset_index(drop=True), use_container_width=True)
                        csv_data = trades_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Скачать отчет в CSV",
                            data=csv_data,
                            file_name=f"US_Aggressive_Report_{datetime.date.today()}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("Сделок не было.")