import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

def typography_audit(train):
    text = train.text.fillna("").astype(str)
    model = train.model.astype(str)
    spaced = text.str.contains(" — ", regex=False)
    dash = text.str.contains("—", regex=False)
    curly = text.map(lambda x: any(c in x for c in ("‘","’","“","”")))
    allowed = model.isin(["claude-opus-4-6","claude-opus-5","glm-5.3","glm-5.3-flash"])
    return {"passages": len(train), "classes": model.nunique(),
            "spaced_em_dash": int(spaced.sum()),
            "spaced_em_dash_violations": int((spaced & ~allowed).sum()),
            "curly_quotes": int(curly.sum()),
            "curly_quotes_claude_glm": int((curly & model.str.startswith(("claude-","glm-"))).sum()),
            "em_dash": int(dash.sum()),
            "em_dash_gemini": int((dash & model.str.startswith("gemini-")).sum()),
            "dash_curly_overlap": int((dash & curly).sum())}

def load_features(train, directory):
    spec = json.loads((directory/"spec.json").read_text())
    ids = train.id.astype(str).tolist()
    def read_csv(name):
        return pd.read_csv(directory/name, dtype={"id":str}).set_index("id").loc[ids]
    flash = read_csv("flash_features.csv").add_prefix("flash:")
    glm = read_csv("glm53_features.csv").add_prefix("glm53:")
    features = pd.concat([flash,glm],axis=1)
    for name in spec["diff_features"]:
        features["d:"+name] = features["flash:"+name]-features["glm53:"+name]
    x54 = features[spec["features_54"]].to_numpy(float)
    paired = pd.read_parquet(directory/"paired_token_features.parquet")
    if "id" in paired.columns:
        paired = paired.set_index("id")
    paired.index = paired.index.astype(str)
    x61 = paired.loc[ids, spec["features_61"]].to_numpy(float)
    return x54,np.hstack((x54,x61))

def grouped_audit(train, directory):
    x54,x115 = load_features(train,directory)
    y = train.model.astype(str).to_numpy()
    groups = train.prompt_id.to_numpy()
    results = {}
    for name, X, C in (("LR54",x54,0.05),("LR115",x115,0.025)):
        predictions = np.empty(len(y),dtype=object)
        glm_probability = np.zeros(len(y))
        for fit, val in GroupKFold(n_splits=5).split(X,y,groups):
            if len(set(y[fit])) != len(set(y)):
                raise ValueError("A training fold is missing classes")
            scaler = StandardScaler().fit(X[fit])
            clf = LogisticRegression(C=C,max_iter=500).fit(scaler.transform(X[fit]),y[fit])
            prob = clf.predict_proba(scaler.transform(X[val]))
            predictions[val] = clf.classes_[prob.argmax(axis=1)]
            glm_probability[val] = prob[:,np.isin(clf.classes_,["glm-5.3","glm-5.3-flash"])].sum(axis=1)
        results[name] = {"balanced_accuracy": float(balanced_accuracy_score(y,predictions)),
                         "glm_binary_balanced_accuracy": float(balanced_accuracy_score(
                             np.isin(y,["glm-5.3","glm-5.3-flash"]),glm_probability>0.5))}
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--pb115-dir",type=Path)
    parser.add_argument("--out",type=Path,default=Path("outputs"))
    args = parser.parse_args()
    train = pd.read_csv(args.train,dtype={"id":str})
    args.out.mkdir(parents=True,exist_ok=True)
    audit = typography_audit(train)
    (args.out/"typography.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
    if args.pb115_dir:
        result = grouped_audit(train,args.pb115_dir)
        (args.out/"grouped_validation.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
