"""Turn a public video CSV (views, likes, title, description) into pipeline rows.

VIEWS PROXY, NOT PURCHASES. n = views (not delivered exposures), y = likes (not purchases).
The outcome is the like rate: a real count out of a real denominator, with creative text,
but it is engagement on organic and branded videos, not purchase rate of an ad.

    PYTHONPATH=src python3 -m crewasis.views_data IN.csv OUT.csv [--sample 20000]

Inputs per row are launch-time only: caption text, platform, channel, publish date.
Views and likes are post-publication counts and are used only as labels and weights.
"""
import argparse

import numpy as np
import pandas as pd

MIN_VIEWS = 1000
TOP_CHANNELS = 50


def convert(path, sample=None, seed=0):
    d = pd.read_csv(path, low_memory=False)
    d = d[d["platform"].isin(["TikTok", "YouTube"])].drop_duplicates("video_id")
    d["pub"] = pd.to_datetime(d["published_date"], errors="coerce")
    text = (d["title"].fillna("") + " " + d["description"].fillna("")).str.strip().str.slice(0, 600)
    keep = (d["views"] >= MIN_VIEWS) & d["likes"].notna() & (d["likes"] <= d["views"]) \
        & d["pub"].notna() & (text.str.len() > 0)
    d, text = d[keep], text[keep]
    chan = d["author_or_channel"].astype("string")
    top = chan.value_counts().head(TOP_CHANNELS).index
    out = pd.DataFrame(dict(
        entry_id=chan.fillna("v" + d["video_id"].astype(str)).to_numpy(),
        company=np.where(chan.isin(top), chan, "other"), market="global", segment="all",
        arm="na", channel=d["platform"].to_numpy(),
        launch_date=d["pub"].to_numpy(), as_of=d["pub"].to_numpy(),
        window_start=d["pub"].dt.to_period("M").dt.to_timestamp().to_numpy(),
        window_end=(d["pub"] + pd.Timedelta(days=1)).to_numpy(),
        concept_id=d["video_id"].astype(str).to_numpy(), concept_text=text.to_numpy(),
        n=d["views"].astype(int).to_numpy(), y=d["likes"].astype(int).to_numpy()))
    if sample and len(out) > sample:
        out = out.sample(sample, random_state=seed)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--sample", type=int)
    a = ap.parse_args()
    o = convert(a.src, a.sample)
    o.to_csv(a.dst, index=False)
    print(len(o), "rows;", o.entry_id.nunique(), "entries;", o.channel.value_counts().to_dict(),
          "; weighted like rate", round(o.y.sum() / o.n.sum(), 4))
