from src.strategies.base_strategy import BaseStrategy
import pandas as pd
import numpy as np
import talib as ta

class ComboStrategy(BaseStrategy):
    @staticmethod
    def generate_signals(candles_df: pd.DataFrame) -> pd.DataFrame:
        """
        Sinh tín hiệu giao dịch cho chiến lược Combo.

        Tham số:
        - candles_df: DataFrame với columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']

        Trả về DataFrame chỉ gồm: ['timestamp', 'signal', 'atr'] và đã lọc bỏ tín hiệu 0.
        """
        df = candles_df.copy()
        df['signal'] = 0
        df['atr'] = 0
        
        # Tính toán các chỉ báo kỹ thuật
        closes = df['close'].values
        highs = df['high'].values
        lows = df['low'].values
        
        sma20 = ta.SMA(closes.astype(float), timeperiod=20)
        macd, macd_signal, macd_hist = ta.MACD(closes.astype(float), fastperiod=5, slowperiod=25, signalperiod=5)
        atrs = ta.ATR(highs.astype(float), lows.astype(float), closes.astype(float), timeperiod=5)
        df['atr'] = [round(atr, 6) if atr is not None and not np.isnan(atr) else 0 for atr in atrs]
        
        # Bỏ qua nến đầu tiên do cần dữ liệu từ nến trước
        for i in range(1, len(df)):
            # Lấy thông tin nến trước và hiện tại
            prev_close = df.iloc[i-1]['close']
            curr_close = df.iloc[i]['close']
            s_prev = sma20[i-1]
            s_curr = sma20[i]
            h = macd_hist[i]
            
            # Bỏ qua nếu thiếu giá trị chỉ báo
            if s_curr is None or s_prev is None or h is None or np.isnan(s_curr) or np.isnan(s_prev) or np.isnan(h):
                continue
            
            # Kiểm tra điều kiện cắt SMA20
            cross_up = prev_close <= s_prev and curr_close > s_curr
            cross_down = prev_close >= s_prev and curr_close < s_curr
            
            # Kiểm tra màu nến
            curr_open = df.iloc[i]['open']
            is_green = curr_close > curr_open
            is_red = curr_close < curr_open
            
            # Điều kiện mua: Cắt lên + nến xanh + đóng cửa trên SMA20 + MACD dương
            buy = cross_up and is_green and curr_close > s_curr and h > 0
            
            # Điều kiện bán: Cắt xuống + nến đỏ + đóng cửa dưới SMA20 + MACD âm
            sell = cross_down and is_red and curr_close < s_curr and h < 0
            
            # Gán tín hiệu
            if buy:
                df.iloc[i, df.columns.get_loc('signal')] = 1  # Tín hiệu MUA
            elif sell:
                df.iloc[i, df.columns.get_loc('signal')] = 2  # Tín hiệu BÁN

        # Chỉ trả về các cột yêu cầu và lọc bỏ signal == 0
        return df.loc[df['signal'] != 0, ['timestamp', 'signal', 'atr']]

    @staticmethod
    def get_chart_data(candles_df: pd.DataFrame) -> dict:
        """
        Trả về dữ liệu biểu đồ gồm candles, ma10, ma20, macdHist.

        Tham số:
        - candles_df: DataFrame nến gốc với columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        """
        closes = candles_df['close'].values
        timestamps = candles_df['timestamp'].values

        ma20 = ta.SMA(closes.astype(float), timeperiod=20)
        _macd, _macd_signal, macd_hist = ta.MACD(closes.astype(float), fastperiod=5, slowperiod=25, signalperiod=5)

        # Xác định index bắt đầu hợp lệ (khi MACD và MA20 đã có giá trị)
        start_macd = BaseStrategy.first_valid_index(macd_hist)
        start_ma20 = BaseStrategy.first_valid_index(ma20)
        start_idx = max(start_macd, start_ma20)

        candles = [
            {
                'time': int(pd.Timestamp(t).timestamp()),
                'open': float(o),
                'high': float(h),
                'low': float(l),
                'close': float(c),
                'volume': int(v)
            }
            for t, o, h, l, c, v in zip(
                candles_df['timestamp'].values[start_idx:],
                candles_df['open'].values[start_idx:],
                candles_df['high'].values[start_idx:],
                candles_df['low'].values[start_idx:],
                candles_df['close'].values[start_idx:],
                candles_df['volume'].values[start_idx:],
            )
        ]

        ma20_data = [
            {'time': int(pd.Timestamp(timestamps[i]).timestamp()), 'value': round(m, 6)}
            for i, m in enumerate(ma20)
            if i >= start_idx and m is not None and not np.isnan(m)
        ]

        macd_hist_data = [
            {
                'time': int(pd.Timestamp(timestamps[i]).timestamp()),
                'value': round(h, 6),
                'color': 'rgba(38,166,154,0.6)' if h >= 0 else 'rgba(239,83,80,0.6)'
            }
            for i, h in enumerate(macd_hist)
            if i >= start_idx and h is not None and not np.isnan(h)
        ]

        return {
            'candles': candles,
            'ma20': ma20_data,
            'macdHist': macd_hist_data
        }
