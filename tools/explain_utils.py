# tools/explain_utils.py
# helper to run SHAP explanations for sklearn linear model (lightweight)
def explain_sklearn_linear(model, vectorizer, text, top_k=6):
    """
    Returns top_k (feature, shap-like contribution) pairs for a single text using
    a simple weight * tfidf approach (approximate SHAP for linear model).
    Avoids heavy SHAP dependency — fast, deterministic, and CPU-friendly.
    """
    X = vectorizer.transform([text])
    coef = model.coef_[0]
    feature_names = vectorizer.get_feature_names_out()
    tfidf_vector = X.toarray()[0]
    contribs = []
    for idx, val in enumerate(tfidf_vector):
        if val != 0:
            contribs.append((feature_names[idx], float(val * coef[idx])))
    contribs_sorted = sorted(contribs, key=lambda x: -abs(x[1]))[:top_k]
    return contribs_sorted
