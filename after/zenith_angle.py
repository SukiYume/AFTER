# fmt: off

# FAST 天顶角与增益：由观测时刻和源坐标算天顶角，再由天顶角和波束得到各频率通道的增益。
#   1. get_za：用 FAST 台址、气象参数和源坐标把 MJD 换成天顶角。
#   2. get_gain：读增益参数表，按天顶角算出九个参考频点的增益，再插值到全部通道。
# 增益和误差的单位是 K/Jy，定标阶段用它把噪声管温度换成 Jy。

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from scipy.interpolate import interp1d

from . import C_M_S, DEFAULT_GAIN_CSV

FAST_LAT          = "25d39m10.626537s"            # FAST 台址纬度
FAST_LON          = "106d51m24.000740s"           # FAST 台址经度
FAST_HEIGHT       = 1110.028801 * u.m             # FAST 台址海拔
PRESSURE          = 925 * u.mBa                   # 折射修正用的气压；mBa 是毫巴列（1e-4 Pa），按这个单位折射修正接近 0
RELATIVE_HUMIDITY = 0.7                           # 折射修正用的相对湿度
TEMPERATURE       = 25 * u.deg_C                  # 折射修正用的气温
REFRACTION_FREQ   = 1250 * u.MHz                  # 折射修正采用的观测频率
GAIN_ZERO         = 25.6                          # 基准增益，K/Jy
ZA_BREAK          = 26.4                          # 天顶角超过这个值后，增益按另一段斜率下降，度
GAIN_FREQS        = np.linspace(1050, 1450, 9)    # 增益参数表的九个参考频点，MHz
GAIN_BAND_RATIO   = 400 / 500                     # 增益表覆盖的中心带宽占接收机带宽的比例


# 计算 UTC MJD 时刻源在 FAST 台址的天顶角，返回度；RA/Dec 是 Astropy 能识别的时角、角度字符串
def get_za(mjd, source_ra, source_dec):

    target = SkyCoord(ra=source_ra, dec=source_dec, frame="icrs")
    frame  = AltAz(
        obstime           = Time(mjd, format="mjd", scale="utc"),
        location          = EarthLocation(lon=FAST_LON, lat=FAST_LAT, height=FAST_HEIGHT),
        pressure          = PRESSURE,
        relative_humidity = RELATIVE_HUMIDITY,
        temperature       = TEMPERATURE,
        obswl             = (C_M_S * u.m / u.s) / REFRACTION_FREQ,
    )

    return target.transform_to(frame).zen.value


# 计算给定天顶角和波束下各频率通道的增益及误差
#   ZA        : 天顶角，度
#   beam      : 波束编号，1 到 19
#   freq_reso : 频率通道数
#   return    : gain 和 gain_err，各是 (freq_reso,) 的数组，单位 K/Jy
def get_gain(ZA, beam, freq_reso):

    # 参数表每个波束有 a、b、c 三行，各乘上 coef 列后是九个参考频点上的分段线性系数
    data                = pd.read_csv(DEFAULT_GAIN_CSV, header=[0, 1])
    rows                = data.beam.beam == f"M{beam:02d}"
    a, b, c             = (data.loc[rows, "freq"] * data.loc[rows, "coef"].values).values
    a_err, b_err, c_err = (data.loc[rows, "freq_err"] * data.loc[rows, "coef"].values).values

    # 天顶角超过 ZA_BREAK 后换一段斜率，第二段加上连续性修正，两段在 ZA_BREAK 处相接
    if ZA > ZA_BREAK:
        gain     = c * ZA + b + ZA_BREAK * (a - c)
        gain_err = c_err * ZA + b_err + ZA_BREAK * (a_err - c_err)
    else:
        gain     = a * ZA + b
        gain_err = a_err * ZA + b_err
    gain, gain_err = gain * GAIN_ZERO, gain_err * GAIN_ZERO

    # 九点曲线线性插值到中心频段的通道，两侧的通道用边界值，不做外推
    center_channel = int(GAIN_BAND_RATIO * freq_reso)
    center_channel = center_channel if center_channel % 2 == 0 else center_channel + 1
    edge_channel   = (freq_reso - center_channel) // 2
    center_freq    = np.linspace(GAIN_FREQS[0], GAIN_FREQS[-1], center_channel)
    gain           = np.hstack([[gain[0]] * edge_channel, interp1d(GAIN_FREQS, gain)(center_freq), [gain[-1]] * edge_channel])
    gain_err       = np.hstack([[gain_err[0]] * edge_channel, interp1d(GAIN_FREQS, gain_err)(center_freq), [gain_err[-1]] * edge_channel])

    return gain, gain_err

# fmt: on
