"""
dating-compatibility-scorer.py  —  OpenGradient Verifiable AI Model #096
==========================================================
NAME    : Dating Compatibility Scorer
DESC    : Scores romantic compatibility between two user profiles.
USE     : Dating apps, matchmaking platforms, social recommendation engines.

INPUT   : 'compat_feat'  shape [1, 5]  float32
#   [0] interest_overlap
#   [1] personality_match
#   [2] location_proximity
#   [3] age_compatibility
#   [4] communication_style
OUTPUT  : 'compatibility_score'  shape [1, 1]  float32
#   [0] compatibility_score

ARCH    : compat_feat[1,5] -> MatMul W[5,1] -> Add B[1,1] -> Sigmoid -> compatibility_score[1,1]
OPSET   : 13  |  IR: 7

PLAYGROUND JSON:
  {"compat_feat": [[0.0, 0.0, 0.0, 0.0, 0.0]]}

RUN     : pip install opengradient python-dotenv numpy && python dating-compatibility-scorer.py
"""
import os, numpy as np
from dotenv import load_dotenv
load_dotenv()

PRIVATE_KEY   = os.getenv("PRIVATE_KEY", "0xYOUR_PRIVATE_KEY")
MODEL_CID     = os.getenv("MODEL_CID_096", os.getenv("MODEL_CID", "PASTE_CID_MODEL_096"))
FEATURE_NAMES = ['interest_overlap', 'personality_match', 'location_proximity', 'age_compatibility', 'communication_style']
OUTPUT_NAMES  = ['compatibility_score']
IN_NAME       = 'compat_feat'
OUT_NAME      = 'compatibility_score'


def extract(values):
    assert len(values)==5, f"Need 5 values, got {len(values)}"
    return np.array([values], dtype=np.float32)


def run_local(values):
    W = np.array([[1.5], [1.8], [1.0], [1.0], [1.5]], dtype=np.float32)
    B = np.array([[-0.1]], dtype=np.float32)
    s = (1/(1+np.exp(-(extract(values)@W+B)))).flatten()
    t = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),"tx_hash":"LOCAL","mode":"local"}


def run_onchain(values):
    import opengradient as og
    c = og.Client(private_key=PRIVATE_KEY)
    r = c.inference.infer(model_cid=MODEL_CID,
            model_input={IN_NAME: extract(values)},
            inference_mode=og.InferenceMode.VANILLA)
    raw = r.model_output.get(OUT_NAME) or list(r.model_output.values())[0]
    s   = np.array(raw).flatten()
    t   = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),
            "tx_hash":r.transaction_hash,
            "explorer":f"https://explorer.opengradient.ai/tx/{r.transaction_hash}",
            "mode":"onchain"}


def show(res, vals):
    print(f"\n  #096 Dating Compatibility Scorer")
    for n,v in zip(FEATURE_NAMES,vals): print(f"    {n:<38} = {v}")
    print(f"  Prediction : {res['prediction']}")
    print(f"  Confidence : {res['confidence']:.1%}")
    print(f"  Scores     : {res['scores']}")
    if res["mode"]=="onchain":
        print(f"  TX Hash    : {res['tx_hash']}")
        print(f"  Explorer   : {res.get('explorer','')}")
    else: print("  [LOCAL MODE — add .env with PRIVATE_KEY + MODEL_CID_096]")


def main():
    use_chain = PRIVATE_KEY!="0xYOUR_PRIVATE_KEY" and MODEL_CID!="PASTE_CID_MODEL_096"
    sample = [1.0, 1.0, 1.0, 1.0, 1.0]
    res = run_onchain(sample) if use_chain else run_local(sample)
    show(res, sample)
    while True:
        try: raw = input(f"  Input (5 values): ").strip()
        except (EOFError,KeyboardInterrupt): break
        if raw.lower() in ("q","quit"): break
        try:
            vals = [float(x.strip()) for x in raw.split(",")]
            show(run_onchain(vals) if use_chain else run_local(vals), vals)
        except Exception as e: print(f"  Error: {e}")

if __name__=="__main__": main()