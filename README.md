# HumanSignal Bot Tespit Modeli

Mobil oyun oturumlarında bir **insanın mı** yoksa bir **botun / emülatörün mü** oynadığını tahmin eden LightGBM modelleri.
Model, yaklaşık **1 dakikalık bir pencere** içindeki dokunma (gesture) ve/veya cihaz sensörü verisinden hesaplanan
özet özellikleri alır ve `0–1` arası bir **bot olasılığı** döndürür.

## Dosyalar

| Dosya | Girdi | Ne zaman kullanılır |
|---|---|---|
| `models/lgbm_v2_both.txt` | Dokunma + sensör (34 özellik) | **Önerilen.** İki veri de varsa |
| `models/lgbm_v2_touch.txt` | Sadece dokunma (14 özellik) | Sensör verisi yoksa |
| `models/lgbm_v2_sensor.txt` | Sadece sensör (20 özellik) | Dokunma verisi yoksa |
| `models/lgbm_v2_report.json` | – | Eşik değerleri ve test sonuçları |

## Eşik değerleri

Eşikler, gerçek insanların yalnızca **%1'i yanlışlıkla bot** olarak işaretlenecek şekilde seçildi.
Değerler `lgbm_v2_report.json` → `<model>.threshold` alanında:

| Model | Eşik | Gerçek emülatör AUC |
|---|---|---|
| `both` | 0.1385 | 0.998 |
| `touch` | 0.1827 | 0.665 |
| `sensor` | 0.3172 | 0.999 |

`olasılık >= eşik` ise pencere **bot** kabul edilir.

> ⚠️ `touch` modeli scripted dokunma botlarını (sabit hız, düz çizgi, eşit aralık) neredeyse %100 yakalar,
> ancak gerçek insan dokunuşunu taklit eden bir emülatörü tek başına ayırt edemez. Mümkünse `both` kullanın.

## Kurulum

```bash
pip install lightgbm==4.7.0 numpy pandas
```

## Hızlı kullanım

```python
import json
import lightgbm as lgb
import pandas as pd

model = lgb.Booster(model_file="models/lgbm_v2_both.txt")
threshold = json.load(open("models/lgbm_v2_report.json"))["both"]["threshold"]

features = {**touch_window_features(gestures), **sensor_window_features(sensors)}  # aşağıdaki fonksiyonlar
X = pd.DataFrame([features])[model.feature_name()]   # kolon sırası önemli

p = float(model.predict(X)[0])
print("bot olasılığı:", round(p, 3), "->", "BOT" if p >= threshold else "İNSAN")
```

---

## Girdi formatı

### Dokunma (gestures)

Pencere içindeki (≈60 sn) hareketlerin listesi, `t_start` sırasına göre. **En az 3 hareket** olmalı.

```python
gestures = [
    {
        "type": "swipe",          # "swipe" veya "tap"
        "t_start": 1543607202659, # ms (epoch)
        "t_stop":  1543607202901, # ms
        "data": [                 # dokunma noktaları
            {"x0": 120.0, "y0": 400.0, "moveX": 125.0, "moveY": 390.0, "vx": 0.21, "vy": -0.40},
            {"moveX": 140.0, "moveY": 360.0, "vx": 0.35, "vy": -0.62},
            ...
        ],
    },
    ...
]
```

- `x0, y0`: hareketin başlangıç noktası (ilk eleman), `moveX, moveY`: sonraki konumlar (ekran pikseli)
- `vx, vy`: o noktadaki anlık hız (dokunma olayının sağladığı değer)

### Sensör

Aynı zaman penceresine ait sensör ölçümleri:

```python
sensors = {
    "accelerometer": [{"x": 0.01, "y": 0.12, "z": 0.99}, ...],   # g
    "gyroscope":     [{"x": 0.002, "y": -0.01, "z": 0.0}, ...],  # rad/s (yoksa boş liste)
    "magnetometer":  [{"x": 22.1, "y": -5.3, "z": -40.2}, ...],  # µT
    "deviceMotion":  [{
        "acceleration": {"x": 0.0, "y": 0.02, "z": -0.01},       # yerçekimsiz ivme
        "accelerationIncludingGravity": {"x": 0.1, "y": 1.2, "z": 9.7},
        "rotation": {"alpha": 10.0, "beta": 35.2, "gamma": -2.1}, # derece
    }, ...],
}
```

---

## Özellik hesaplama

Model ham veriyi değil, aşağıdaki fonksiyonların ürettiği özellikleri bekler.
**Eğitimde kullanılan formüllerin birebir aynısıdır, değiştirmeyin**, aksi halde tahminler anlamsızlaşır.

```python
import math
import numpy as np


# ---------------------------------------------------------------- dokunma
def _safe_div(a, b):
    return a / b if b > 1e-9 else 0.0


def _gesture_features(g):
    """Tek bir hareketin özellikleri."""
    pts = g.get("data") or []
    n = len(pts)
    f = dict(is_swipe=1.0 if g.get("type") == "swipe" else 0.0,
             duration_ms=float(g.get("t_stop", 0) - g.get("t_start", 0)),
             straightness=0.0, max_dev_rel=0.0, step_cv=0.0, speed_cv=0.0, peak_pos=0.0, accel_mean=0.0)
    if n == 0:
        return f

    x0, y0 = pts[0].get("x0", 0.0), pts[0].get("y0", 0.0)
    xs = np.array([x0] + [p.get("moveX", x0) for p in pts], dtype=float)
    ys = np.array([y0] + [p.get("moveY", y0) for p in pts], dtype=float)
    vx = np.array([p.get("vx", 0.0) for p in pts], dtype=float)
    vy = np.array([p.get("vy", 0.0) for p in pts], dtype=float)

    steps = np.hypot(np.diff(xs), np.diff(ys))
    path = steps.sum()
    disp = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
    f["straightness"] = _safe_div(disp, path) if path > 0 else 1.0
    if disp > 1e-6:
        ux, uy = (xs[-1] - xs[0]) / disp, (ys[-1] - ys[0]) / disp
        f["max_dev_rel"] = np.abs((xs - xs[0]) * uy - (ys - ys[0]) * ux).max() / disp
    if len(steps):
        f["step_cv"] = _safe_div(steps.std(), steps.mean())

    sp = np.hypot(vx, vy)
    f["speed_cv"] = _safe_div(sp.std(), sp.mean())
    f["peak_pos"] = float(np.argmax(sp)) / (n - 1) if n > 1 else 0.0
    if n > 1:
        f["accel_mean"] = np.diff(sp).mean()
    return f


def touch_window_features(gestures, prev_t_start=None):
    """Pencere (≈60 sn, en az 3 hareket) için 14 dokunma özelliği.

    prev_t_start: aynı oturumda bu pencereden hemen önceki hareketin t_start'ı (varsa).
                  Eğitimde ilk hareketin aralığı da sayıldığı için verilmesi önerilir.
    """
    gestures = sorted(gestures, key=lambda g: g["t_start"])
    rows = [_gesture_features(g) for g in gestures]
    dur = np.array([r["duration_ms"] for r in rows])
    swipe = np.array([r["is_swipe"] for r in rows]) == 1
    ts = [g["t_start"] for g in gestures]
    gap = np.diff(([prev_t_start] if prev_t_start is not None else []) + ts).astype(float)
    gap = gap[gap > 0]

    med = lambda a: float(np.median(a)) if len(a) else -1.0
    std = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else -1.0   # pandas .std() ile aynı
    sw = lambda k: med([r[k] for r, s in zip(rows, swipe) if s])

    return dict(
        n_gest=float(len(rows)), swipe_frac=float(swipe.mean()),
        dur_med=med(dur), dur_std=std(dur),
        gap_med=med(gap), gap_std=std(gap),
        gap_cv=std(gap) / med(gap) if len(gap) > 1 and med(gap) > 0 else -1.0,
        tap_dur_std=std(dur[~swipe]),
        sw_speed_cv=sw("speed_cv"), sw_step_cv=sw("step_cv"), sw_maxdev=sw("max_dev_rel"),
        sw_straight=sw("straightness"), sw_peak=sw("peak_pos"), sw_accel=sw("accel_mean"),
    )


# ---------------------------------------------------------------- sensör
SENSOR_FEATURES = [
    "acc_n", "acc_mag_mean", "acc_mag_std", "acc_axis_std", "acc_jerk_mean", "acc_jerk_p95",
    "acc_repeat_frac", "acc_unique_frac", "tilt_mean", "tilt_std", "lin_mag_mean", "lin_mag_std",
    "lin_mag_p95", "rot_std", "rot_diff_mean", "mag_std", "mag_repeat_frac", "gyro_present",
    "gyro_mag_mean", "gyro_mag_std",
]


def _xyz(lst, key=None):
    out = []
    for e in lst or []:
        v = e.get(key) if key else e
        if isinstance(v, dict) and v.get("x") is not None:
            out.append((v.get("x", 0.0), v.get("y", 0.0), v.get("z", 0.0)))
    return np.array(out, dtype=float).reshape(-1, 3)


def _repeat_frac(a):
    if len(a) < 2:
        return 0.0
    return float(np.all(np.diff(a, axis=0) == 0, axis=1).mean())


def sensor_window_features(d):
    """Pencere (≈60 sn) için 20 sensör özelliği."""
    f = dict.fromkeys(SENSOR_FEATURES, 0.0)

    acc = _xyz(d.get("accelerometer"))
    f["acc_n"] = float(len(acc))
    if len(acc) >= 2:
        mag = np.linalg.norm(acc, axis=1)
        f["acc_mag_mean"], f["acc_mag_std"] = mag.mean(), mag.std()
        f["acc_axis_std"] = acc.std(axis=0).sum()
        jerk = np.linalg.norm(np.diff(acc, axis=0), axis=1)
        f["acc_jerk_mean"], f["acc_jerk_p95"] = jerk.mean(), np.percentile(jerk, 95)
        f["acc_repeat_frac"] = _repeat_frac(acc)
        f["acc_unique_frac"] = len(np.unique(acc, axis=0)) / len(acc)
        tilt = np.degrees(np.arccos(np.clip(np.abs(acc[:, 2]) / np.maximum(mag, 1e-6), 0, 1)))
        f["tilt_mean"], f["tilt_std"] = tilt.mean(), tilt.std()

    dm = d.get("deviceMotion") or []
    lin = _xyz(dm, "acceleration")
    if len(lin) >= 2:
        lm = np.linalg.norm(lin, axis=1)
        f["lin_mag_mean"], f["lin_mag_std"], f["lin_mag_p95"] = lm.mean(), lm.std(), np.percentile(lm, 95)
    rot = np.array([(e["rotation"].get("beta", 0.0), e["rotation"].get("gamma", 0.0))
                    for e in dm if isinstance(e.get("rotation"), dict)
                    and e["rotation"].get("beta") is not None], dtype=float).reshape(-1, 2)
    if len(rot) >= 2:
        f["rot_std"] = rot.std(axis=0).sum()
        f["rot_diff_mean"] = np.abs(np.diff(rot, axis=0)).sum(axis=1).mean()

    mag3 = _xyz(d.get("magnetometer"))
    if len(mag3) >= 2:
        f["mag_std"] = mag3.std(axis=0).sum()
        f["mag_repeat_frac"] = _repeat_frac(mag3)

    gyr = _xyz(d.get("gyroscope"))
    if len(gyr) >= 2:
        gm = np.linalg.norm(gyr, axis=1)
        f["gyro_present"], f["gyro_mag_mean"], f["gyro_mag_std"] = 1.0, gm.mean(), gm.std()

    return {k: float(v) for k, v in f.items()}
```

---

## Notlar

- **Kolon sırası:** `pd.DataFrame([...])[model.feature_name()]` ile modelin beklediği sıraya getirin.
- **Pencere uzunluğu:** Model ~60 saniyelik pencerelerle eğitildi. Çok daha kısa/uzun pencerelerde doğruluk düşebilir.
  Uzun bir oturumu 60 sn'lik parçalara bölüp her parçayı ayrı skorlayın; oturum kararı için ör. parçaların
  ortalamasını veya "bot sayılan parça oranı"nı kullanabilirsiniz.
- **Eksik değerler:** Hesaplanamayan dokunma istatistikleri `-1`, eksik sensörler `0` olarak kodlanır
  (yukarıdaki fonksiyonlar bunu zaten yapar). Bunları `NaN` ile değiştirmeyin.
- **Toplu tahmin:** Birden fazla pencere için satırları bir DataFrame'de toplayıp `model.predict(X)` tek seferde çağırın.
