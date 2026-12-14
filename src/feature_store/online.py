"""Online Feature Store (Redis): материализация признаков из PostgreSQL и Python API для чтения.

Ключи Redis:
  features:client:<sk_id_curr>  - JSON с признаками клиента (последний срез)
  features:meta                 - когда и сколько клиентов материализовано, версия признаков
  macro:key_rate                - текущая ключевая ставка ЦБ (из веб-скрапинга)

Запуск из корня проекта:  python -m src.feature_store.online --sample test
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import redis

from src.config import REDIS_URL
from src.db import get_engine, read_sql

CLIENT_KEY = "features:client:{}"
META_KEY = "features:meta"
MACRO_KEY = "macro:key_rate"
SERVICE_COLS = {"sk_id_curr", "feature_timestamp", "bureau_feature_timestamp", "feature_version"}


def get_redis(url=REDIS_URL):
    return redis.Redis.from_url(url, decode_responses=True)


def _clean(value):
    """numpy-типы -> обычные Python-типы для JSON."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    return value


class OnlineFeatureStore:
    def __init__(self, client=None):
        self.r = client if client is not None else get_redis()

    # ---------- запись ----------
    def write_frame(self, df, version="v1", batch=5000):
        """Пишет признаки из DataFrame (по строке на клиента) в Redis пакетами."""
        features = [c for c in df.columns if c not in SERVICE_COLS]
        records = df[["sk_id_curr"] + features].to_dict("records")
        for start in range(0, len(records), batch):
            pipe = self.r.pipeline(transaction=False)
            for rec in records[start:start + batch]:
                cid = int(rec.pop("sk_id_curr"))
                pipe.set(CLIENT_KEY.format(cid), json.dumps({k: _clean(v) for k, v in rec.items()}, ensure_ascii=False))
            pipe.execute()
        self.r.hset(META_KEY, mapping={"materialized_at": datetime.now(timezone.utc).isoformat(),
                                       "clients": len(records), "feature_version": version})
        return len(records)

    def materialize(self, engine, sample=None, limit=None):
        """Последний срез из offline-хранилища -> Redis. sample='test' - только клиенты тестовой выборки."""
        where = "" if sample is None else (f"WHERE sk_id_curr IN (SELECT sk_id_curr FROM features.client_features "
                                           f"WHERE sample = '{sample}')")
        lim = f"LIMIT {int(limit)}" if limit else ""
        df = read_sql(engine, f"SELECT * FROM feature_store.latest_features {where} ORDER BY sk_id_curr {lim}")
        version = str(df["feature_version"].iloc[0]) if len(df) else "v1"
        return self.write_frame(df, version=version)

    def set_macro(self, key_rate, rate_date):
        self.r.hset(MACRO_KEY, mapping={"key_rate": float(key_rate), "rate_date": str(rate_date)})

    # ---------- чтение (Python API) ----------
    def get(self, sk_id_curr):
        """Признаки клиента или None, если клиента нет в онлайн-хранилище."""
        raw = self.r.get(CLIENT_KEY.format(int(sk_id_curr)))
        return json.loads(raw) if raw else None

    def get_many(self, ids):
        raws = self.r.mget([CLIENT_KEY.format(int(i)) for i in ids])
        return {int(i): json.loads(raw) for i, raw in zip(ids, raws) if raw}

    def get_macro(self):
        m = self.r.hgetall(MACRO_KEY)
        return {"key_rate": float(m["key_rate"]), "rate_date": m["rate_date"]} if m else None

    def meta(self):
        return self.r.hgetall(META_KEY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Материализация признаков PostgreSQL -> Redis")
    parser.add_argument("--sample", default="test", help="train / test / all (по умолчанию test)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    store = OnlineFeatureStore()
    n = store.materialize(get_engine(), sample=None if args.sample == "all" else args.sample, limit=args.limit)
    print(f"В Redis записано клиентов: {n}")
